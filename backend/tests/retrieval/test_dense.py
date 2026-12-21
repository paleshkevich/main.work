"""Тесты dense-реализации слоя retrieval (ToDo-09).

Запуск из корня репозитория: python -m pytest backend/tests/retrieval -v

indexer.embed и indexer.search мокаются: реальных Ollama/Qdrant и сети нет.
Проверяется контракт SearchResult (ToDo-09):
- found — список Found в порядке убывания score (упорядоченность);
- queries — ровно [query] (без rewriting);
- поля Found (file/text/score/header/metadata) маппятся из payload точки;
- ошибки: эмбеддинг (EmbeddingError/RequestException) пробрасывается как
  есть (routes.py -> 502 Ollama), ошибки хранилища -> RetrievalError
  (routes.py -> 502 Qdrant);
- retrieval.search делегирует активной реализации dense.search
  (retrieval.search-тесты выставляют SEARCH_MODE=dense явно: дефолт
  диспетчера — crag, ADR-015).
"""
import os
import sys

import pytest
import requests as requests_lib

BACKEND_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import retrieval as retrieval_package  # noqa: E402
import settings as settings_module  # noqa: E402
import vector_db.indexer as indexer  # noqa: E402
from retrieval import Found, RetrievalError, SearchResult  # noqa: E402
from retrieval import dense as dense_module  # noqa: E402

# Минимальный валидный конфиг (обязательные секции Settings, ToDo-22):
# retrieval.search -> _maybe_rewrite -> threshold_chars() -> load_settings()
# читает config.yaml (fail-fast при отсутствии файла, ToDo-22) — тесты
# делегирования подменяют CONFIG_PATH на валидный файл.
VALID_CONFIG = """\
llm:
  base_url: http://host.docker.internal:11434/v1
  model: llm-test-model
  max_tokens: 2048
ollama:
  host: host.docker.internal:11434
  model: embed-test-model
qdrant:
  host: qdrant:6333
  port: 6333
  collection: docs
  vector_size: 1024
docs:
  path: /data/md
"""


class FakePoint:
    """Заглушка точки Qdrant: payload + score (как в ответе query_points)."""

    def __init__(self, payload, score=0.9):
        self.payload = payload
        self.score = score


def make_points(n: int = 3):
    """Точки Qdrant с убывающими скорами (0.9, 0.8, ...) — как в выдаче Qdrant."""
    return [
        FakePoint(
            {
                "content": f"Содержимое чанка {i}",
                "metadata": {
                    "path": f"01_obzor/doc{i}.md",
                    "header": f"Заголовок {i}",
                    "chunk_idx": i,
                    "file_hash": "abc",
                },
            },
            score=0.9 - 0.1 * i,
        )
        for i in range(n)
    ]


@pytest.fixture
def embed_calls(monkeypatch):
    """Мок indexer.embed: записи вызовов + один вектор на каждый текст."""
    calls = []

    def fake_embed(texts):
        calls.append(list(texts))
        return [[0.1] * 768 for _ in texts]

    monkeypatch.setattr(indexer, "embed", fake_embed)
    return calls


@pytest.fixture
def search_state(monkeypatch):
    """Мок indexer.search: настраиваемые точки + записи вызовов."""
    state = {"points": make_points(), "calls": []}

    def fake_search(vector, limit=5):
        state["calls"].append({"vector": vector, "limit": limit})
        return state["points"][:limit]

    monkeypatch.setattr(indexer, "search", fake_search)
    return state


# --- Контракт SearchResult -----------------------------------------------------


def test_search_returns_search_result_contract(embed_calls, search_state):
    result = dense_module.search("как настроить qdrant")
    assert isinstance(result, SearchResult)
    assert all(isinstance(f, Found) for f in result.found)
    assert len(result.found) == 3


def test_queries_equals_original_query(embed_calls, search_state):
    """queries — ровно [query]: без rewriting (ToDo-13) журнал получает вопрос."""
    result = dense_module.search("что такое RAG")
    assert result.queries == ["что такое RAG"]


def test_found_sorted_by_score_desc(embed_calls, monkeypatch):
    """found в порядке убывания score (контракт SearchResult), даже если
    хранилище вернуло точки вперемешку."""
    points = [
        FakePoint({"content": "a", "metadata": {"path": "a.md"}}, score=0.5),
        FakePoint({"content": "b", "metadata": {"path": "b.md"}}, score=0.95),
        FakePoint({"content": "c", "metadata": {"path": "c.md"}}, score=0.7),
    ]
    monkeypatch.setattr(indexer, "search", lambda vector, limit=5: points)
    result = dense_module.search("вопрос")

    assert [f.score for f in result.found] == [0.95, 0.7, 0.5]
    assert [f.file for f in result.found] == ["b.md", "c.md", "a.md"]


def test_found_fields_mapped_from_payload(embed_calls, search_state):
    """file/text/score/header/metadata берутся из payload точки Qdrant."""
    result = dense_module.search("вопрос")
    point = search_state["points"][0]
    found = result.found[0]
    assert found.file == point.payload["metadata"]["path"]  # rel-путь от docs/
    assert found.text == point.payload["content"]
    assert found.header == point.payload["metadata"]["header"]
    assert found.metadata == point.payload["metadata"]
    assert isinstance(found.score, float)
    assert found.score == pytest.approx(point.score)


def test_embed_called_with_single_query(embed_calls, search_state):
    """indexer.embed вызывается ровно с [query]."""
    dense_module.search("вопрос про чанкер")
    assert embed_calls == [["вопрос про чанкер"]]


def test_search_vector_forwarded_to_indexer(embed_calls, search_state):
    """Вектор первого (единственного) запроса уходит в indexer.search."""
    dense_module.search("вопрос")
    assert search_state["calls"][0]["vector"] == [0.1] * 768


def test_limit_forwarded_to_indexer(embed_calls, search_state):
    dense_module.search("вопрос", limit=2)
    assert search_state["calls"][0]["limit"] == 2


def test_default_limit_is_eight(embed_calls, search_state):
    """Эксперимент ToDo-13/02 (topk): дефолт 8 чанков в промпт."""
    dense_module.search("вопрос")
    assert search_state["calls"][0]["limit"] == 8


def test_limit_slices_results(embed_calls, search_state):
    search_state["points"] = make_points(3)
    result = dense_module.search("вопрос", limit=2)
    assert len(result.found) == 2


# --- Маппинг граничных случаев ---------------------------------------------------


def test_payload_without_metadata_defaults(embed_calls, monkeypatch):
    """payload без metadata -> пустые file/header/metadata, text сохранён."""
    monkeypatch.setattr(
        indexer, "search", lambda vector, limit=5: [FakePoint({"content": "текст"})]
    )
    result = dense_module.search("вопрос")
    assert result.found[0].file == ""
    assert result.found[0].header == ""
    assert result.found[0].metadata == {}
    assert result.found[0].text == "текст"


def test_payload_not_dict_defaults(embed_calls, monkeypatch):
    """payload не словарь -> весь Found из дефолтов."""
    monkeypatch.setattr(
        indexer, "search", lambda vector, limit=5: [FakePoint("не словарь")]
    )
    result = dense_module.search("вопрос")
    assert result.found[0].file == ""
    assert result.found[0].text == ""
    assert result.found[0].metadata == {}


def test_metadata_not_dict_defaults(embed_calls, monkeypatch):
    """metadata не словарь -> пустые file/header/metadata."""
    monkeypatch.setattr(
        indexer,
        "search",
        lambda vector, limit=5: [FakePoint({"content": "т", "metadata": "мусор"})],
    )
    result = dense_module.search("вопрос")
    assert result.found[0].metadata == {}
    assert result.found[0].file == ""


def test_score_none_defaults_to_zero(embed_calls, monkeypatch):
    """score None (нет скоринга) -> 0.0, точка не теряется."""
    monkeypatch.setattr(
        indexer,
        "search",
        lambda vector, limit=5: [FakePoint({"content": "т", "metadata": {}}, score=None)],
    )
    result = dense_module.search("вопрос")
    assert result.found[0].score == 0.0


def test_empty_search_results_empty_found_with_query(embed_calls, monkeypatch):
    """Пустая выдача -> found=[], queries=[query] (отказ ТЗ, журнал ведётся)."""
    monkeypatch.setattr(indexer, "search", lambda vector, limit=5: [])
    result = dense_module.search("абракадабра")
    assert result.found == []
    assert result.queries == ["абракадабра"]


# --- Ошибки: эмбеддинг пробрасывается, поиск -> RetrievalError -------------------


def test_embedding_error_propagates_unchanged(embed_calls, search_state, monkeypatch):
    """EmbeddingError из эмбеддинга не глотается (routes.py -> 502 Ollama)."""

    def boom(texts):
        raise indexer.EmbeddingError("Ollama недоступна после 3 попыток")

    monkeypatch.setattr(indexer, "embed", boom)
    with pytest.raises(indexer.EmbeddingError):
        dense_module.search("вопрос")


def test_request_exception_from_embed_propagates(search_state, monkeypatch):
    """RequestException из эмбеддинга пробрасывается (routes.py -> 502 Ollama)."""

    def boom(texts):
        raise requests_lib.exceptions.ConnectionError("mock ollama down")

    monkeypatch.setattr(indexer, "embed", boom)
    with pytest.raises(requests_lib.exceptions.RequestException):
        dense_module.search("вопрос")


def test_search_error_wrapped_in_retrieval_error(embed_calls, monkeypatch):
    """Любая ошибка этапа поиска -> RetrievalError (routes.py -> 502 Qdrant)."""

    def boom(vector, limit=5):
        raise requests_lib.exceptions.ConnectionError("mock qdrant down")

    monkeypatch.setattr(indexer, "search", boom)
    with pytest.raises(RetrievalError, match="Векторное хранилище недоступно"):
        dense_module.search("вопрос")


def test_runtime_error_from_search_wrapped(embed_calls, monkeypatch):
    """Непредвиденная ошибка хранилища тоже -> RetrievalError (502 Qdrant)."""

    def boom(vector, limit=5):
        raise RuntimeError("mock qdrant bug")

    monkeypatch.setattr(indexer, "search", boom)
    with pytest.raises(RetrievalError):
        dense_module.search("вопрос")


def test_runtime_error_from_embed_propagates(embed_calls, search_state, monkeypatch):
    """Ошибка вне перехватываемых типов из эмбеддинга идёт наружу (500 в API)."""

    def boom(texts):
        raise RuntimeError("непредвиденная ошибка")

    monkeypatch.setattr(indexer, "embed", boom)
    with pytest.raises(RuntimeError):
        dense_module.search("вопрос")


# --- Единая точка: retrieval.search делегирует dense.search (SEARCH_MODE=dense) ---


def test_retrieval_search_delegates_to_dense(
    monkeypatch, tmp_path, embed_calls, search_state
):
    """retrieval.search — единая точка входа (ADR-015): при SEARCH_MODE=dense
    вызывается dense.search, limit доходит до indexer.search."""
    config = tmp_path / "config.yaml"
    config.write_text(VALID_CONFIG, encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()
    monkeypatch.setenv("SEARCH_MODE", "dense")
    result = retrieval_package.search("вопрос", limit=2)

    assert isinstance(result, SearchResult)
    assert result.queries == ["вопрос"]
    assert len(result.found) == 2
    # dense реально вызывался: indexer.search получил вектор и limit
    assert search_state["calls"][0]["vector"] == [0.1] * 768
    assert search_state["calls"][0]["limit"] == 2


def test_retrieval_search_error_mapping_sources(
    monkeypatch, tmp_path, embed_calls
):
    """RetrievalError из dense проходит через retrieval.search наружу."""
    config = tmp_path / "config.yaml"
    config.write_text(VALID_CONFIG, encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()
    monkeypatch.setenv("SEARCH_MODE", "dense")

    def boom(vector, limit=5):
        raise RuntimeError("mock qdrant down")

    monkeypatch.setattr(indexer, "search", boom)
    with pytest.raises(RetrievalError):
        retrieval_package.search("вопрос")
