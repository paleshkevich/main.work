"""Тесты диспетчера retrieval.search по env SEARCH_MODE (ToDo-15, ADR-015).

Запуск из корня репозитория:
python -m pytest backend/tests/retrieval/test_search_mode.py -v

Реализации (crag/dense/fusion) и rewrite мокаются через monkeypatch.setattr —
реальных Qdrant/Ollama/LLM и сети нет. autouse-фикстуры test_api.py действуют
только внутри test_api.py, поэтому здесь свои изоляции:
- load_settings -> объект с `search=SimpleNamespace(mode=...)` (health);
- _qdrant_available/requests.get -> фейки (health, без сети);
- main.index_at_startup -> no-op (lifespan TestClient).
Проверяется:
- SEARCH_MODE не задан/пуст -> crag.search, dense/fusion не зовутся;
- dense -> dense.search; короткий запрос уходит как есть, длинный сжимается
  extract_query (мок) до поиска;
- hybrid -> fusion.fuse (с rewrite);
- crag внешний rewrite не применяет (своё расширение внутри);
- невалидный SEARCH_MODE -> ConfigError (fail-fast при старте);
- GET /api/health отдаёт search_mode (HealthResponse) для всех режимов.
"""
import os
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import main as main_module  # noqa: E402
import retrieval as retrieval_package  # noqa: E402
import routes as routes_module  # noqa: E402
import settings as settings_module  # noqa: E402
from retrieval import crag as crag_module  # noqa: E402
from retrieval import dense as dense_module  # noqa: E402
from retrieval import fusion as fusion_module  # noqa: E402
from retrieval import rewrite as rewrite_module  # noqa: E402
from settings import SEARCH_MODE_ENV  # noqa: E402

REWRITTEN = "краткий поисковый запрос"
RESULT = SimpleNamespace(found=[], queries=["q"])


@pytest.fixture(autouse=True)
def reset_settings_cache_fixture():
    """Сброс кэша настроек: невалидный SEARCH_MODE в кэше не переживает тест."""
    settings_module.reset_settings_cache()
    yield
    settings_module.reset_settings_cache()


@pytest.fixture(autouse=True)
def mode_mocks(monkeypatch):
    """Моки всех реализаций поиска + rewrite; возвращает записи вызовов.

    Изоляция от внешнего SEARCH_MODE не нужна: каждый тест задаёт режим явно
    (или удаляет env), а monkeypatch сам откатывает setenv/delenv.
    """
    calls = {"crag": [], "dense": [], "fusion": [], "extract": []}

    def fake_crag(query, limit=5):
        calls["crag"].append({"query": query, "limit": limit})
        return RESULT

    def fake_dense(query, limit=5):
        calls["dense"].append({"query": query, "limit": limit})
        return RESULT

    def fake_fuse(query, limit=5):
        calls["fusion"].append({"query": query, "limit": limit})
        return RESULT

    def fake_extract(long_text):
        calls["extract"].append(long_text)
        return REWRITTEN

    monkeypatch.setattr(crag_module, "search", fake_crag)
    monkeypatch.setattr(dense_module, "search", fake_dense)
    monkeypatch.setattr(fusion_module, "fuse", fake_fuse)
    monkeypatch.setattr(rewrite_module, "extract_query", fake_extract)
    monkeypatch.setattr(rewrite_module, "threshold_chars", lambda: 10)
    # ToDo-23: перед extract_query длинный вход сжимается condense_question;
    # фиксируем малый бюджет, чтобы сжатие не зависело от config.yaml.
    monkeypatch.setattr(rewrite_module, "question_max_chars", lambda: 40)
    return calls


# --- crag (дефолт) ---------------------------------------------------------------


def test_default_mode_is_crag(monkeypatch, mode_mocks):
    """SEARCH_MODE не задан -> crag.search, dense/fusion не вызываются."""
    monkeypatch.delenv(SEARCH_MODE_ENV, raising=False)
    assert retrieval_package.search("вопрос") is RESULT
    assert mode_mocks["crag"] == [{"query": "вопрос", "limit": 5}]
    assert mode_mocks["dense"] == []
    assert mode_mocks["fusion"] == []


def test_empty_env_is_crag(monkeypatch, mode_mocks):
    """Пустое env SEARCH_MODE -> crag.search."""
    monkeypatch.setenv(SEARCH_MODE_ENV, "   ")
    retrieval_package.search("вопрос")
    assert len(mode_mocks["crag"]) == 1
    assert mode_mocks["dense"] == []
    assert mode_mocks["fusion"] == []


def test_crag_no_external_rewrite(mode_mocks):
    """crag внешний rewrite не применяет: длинный запрос уходит как есть."""
    long_query = "длинный запрос без rewrite " * 3
    retrieval_package.search(long_query)
    assert mode_mocks["crag"] == [{"query": long_query, "limit": 5}]
    assert mode_mocks["extract"] == []


# --- dense ------------------------------------------------------------------------


def test_dense_short_query_as_is(monkeypatch, mode_mocks):
    """dense: короткий запрос уходит в dense.search без extract_query."""
    monkeypatch.setenv(SEARCH_MODE_ENV, "dense")
    retrieval_package.search("вопрос")
    assert mode_mocks["dense"] == [{"query": "вопрос", "limit": 5}]
    assert mode_mocks["extract"] == []
    assert mode_mocks["crag"] == []
    assert mode_mocks["fusion"] == []


def test_dense_long_query_rewritten(monkeypatch, mode_mocks):
    """dense: длинный запрос (> rewrite.threshold_chars) сжимается
    `condense_question` до `question_max_chars` и уходит в extract_query."""
    monkeypatch.setenv(SEARCH_MODE_ENV, "dense")
    long_query = "о" * 50  # без признаков вопроса -> head+tail, длина <= 40
    retrieval_package.search(long_query)
    assert len(mode_mocks["extract"]) == 1
    assert len(mode_mocks["extract"][0]) <= 40
    assert mode_mocks["extract"][0] != long_query
    assert mode_mocks["dense"] == [{"query": REWRITTEN, "limit": 5}]


# --- hybrid -----------------------------------------------------------------------


def test_hybrid_uses_fusion_with_rewrite(monkeypatch, mode_mocks):
    """hybrid: fusion.fuse с rewrite длинных; dense/crag не зовутся."""
    monkeypatch.setenv(SEARCH_MODE_ENV, "hybrid")
    long_query = "о" * 50
    retrieval_package.search(long_query)
    assert mode_mocks["fusion"] == [{"query": REWRITTEN, "limit": 5}]
    assert mode_mocks["dense"] == []
    assert mode_mocks["crag"] == []


def test_hybrid_short_query_no_rewrite(monkeypatch, mode_mocks):
    """hybrid: короткий запрос (<= rewrite.threshold_chars) уходит в fusion.fuse
    как есть, extract_query не вызывается."""
    monkeypatch.setenv(SEARCH_MODE_ENV, "hybrid")
    retrieval_package.search("вопрос")
    assert mode_mocks["fusion"] == [{"query": "вопрос", "limit": 5}]
    assert mode_mocks["extract"] == []
    assert mode_mocks["dense"] == []
    assert mode_mocks["crag"] == []


# --- невалидный режим -------------------------------------------------------------


def test_invalid_mode_config_error(monkeypatch, mode_mocks):
    """Невалидный SEARCH_MODE -> ConfigError из settings.search_mode (fail-fast)."""
    monkeypatch.setenv(SEARCH_MODE_ENV, "rerank")
    with pytest.raises(settings_module.ConfigError):
        retrieval_package.search("вопрос")


def test_invalid_mode_config_error_on_load_settings(monkeypatch):
    """Невалидный SEARCH_MODE -> ConfigError при load_settings() (старт backend)."""
    monkeypatch.setenv(SEARCH_MODE_ENV, "typo-mode")
    monkeypatch.setattr(
        settings_module,
        "load_config",
        lambda: {
            "llm": {"base_url": "http://x", "model": "m", "max_tokens": 10},
            "ollama": {"host": "h", "model": "e"},
            "qdrant": {
                "host": "q",
                "port": 6333,
                "collection": "docs",
                "vector_size": 768,
            },
            "docs": {"path": "/data"},
        },
    )
    with pytest.raises(settings_module.ConfigError):
        settings_module.load_settings()


# --- HealthResponse.search_mode (/api/health) -------------------------------------


@pytest.fixture(autouse=True)
def api_mocks(monkeypatch):
    """Изоляция /api/health от config.yaml и внешних сервисов (своя, не из test_api).

    load_settings подменяется объектом с search.mode из текущего env SEARCH_MODE
    (lambda — читает env на момент запроса); Qdrant/Ollama — фейки без сети.
    """
    monkeypatch.setattr(
        routes_module,
        "load_settings",
        lambda: SimpleNamespace(
            search=SimpleNamespace(mode=os.getenv(SEARCH_MODE_ENV, "crag"))
        ),
    )
    monkeypatch.setattr(routes_module, "_qdrant_available", lambda: True)
    monkeypatch.setattr(
        routes_module,
        "requests",
        SimpleNamespace(
            get=lambda *args, **kwargs: SimpleNamespace(
                status_code=200,
                raise_for_status=lambda: None,
                json=lambda: {},
            )
        ),
    )
    monkeypatch.setattr(main_module, "index_at_startup", lambda: None)


@pytest.mark.parametrize("mode", ["crag", "dense", "hybrid"])
def test_health_reports_search_mode(monkeypatch, mode):
    """GET /api/health отдаёт search_mode == режим из env SEARCH_MODE."""
    monkeypatch.setenv(SEARCH_MODE_ENV, mode)
    with TestClient(main_module.app) as client:
        data = client.get("/api/health").json()
    assert data["search_mode"] == mode
