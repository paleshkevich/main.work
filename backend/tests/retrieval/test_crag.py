"""Тесты варианта crag — двухраундовый поиск по порогу уверенности (ToDo-13/07).

Запуск из корня репозитория: python -m pytest backend/tests/retrieval/test_crag.py -v

indexer.embed, indexer.search, LLM-вызов (requests.post через crag.load_settings)
мокаются: реальных Ollama/Qdrant и сети нет. Проверяется контракт ToDo-13/07:
1. score top-1 >= crag.threshold (0.75) -> один раунд, queries = [query];
2. score top-1 < порога, короткий запрос -> 2-й раунд с crag.top_k (20),
   без LLM, queries = [query];
3. score top-1 < порога, длинный запрос (len > rewrite.threshold_chars) ->
   2-й раунд по расширенному LLM запросу, queries = [query, expanded];
4. пустой 2-й раунд -> возвращается 1-й (не ухудшать), queries = [query].
Граничные: пустая выдача 1-го раунда и score top-1 < 0 — 2-й не запускается;
параметры читаются из config.yaml, некорректные -> дефолты (0.75 / 20).
"""
import os
import sys
from types import SimpleNamespace

import pytest

BACKEND_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import retrieval as retrieval_package  # noqa: E402
import settings as settings_module  # noqa: E402
import vector_db.indexer as indexer  # noqa: E402
from retrieval import SearchResult  # noqa: E402
from retrieval import crag as crag_module  # noqa: E402
from retrieval import rewrite as rewrite_module  # noqa: E402

THRESHOLD = 0.75
TOP_K = 20
THRESHOLD_CHARS = 2000
EXPANDED = "институт плоской космологии основание Квадратов 1889"


class FakePoint:
    """Заглушка точки Qdrant: payload + score (как в ответе query_points)."""

    def __init__(self, payload, score=0.9):
        self.payload = payload
        self.score = score


def make_points(n: int = 3, top_score: float = 0.9):
    """Точки с убывающими скорами от top_score — как в выдаче Qdrant."""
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
            score=round(top_score - 0.1 * i, 2),
        )
        for i in range(n)
    ]


@pytest.fixture
def embed_calls(monkeypatch):
    """Мок indexer.embed: записи вызовов + один вектор на каждый текст."""
    calls = []

    def fake_embed(texts):
        calls.append(list(texts))
        return [[0.1] * 1024 for _ in texts]

    monkeypatch.setattr(indexer, "embed", fake_embed)
    return calls


@pytest.fixture
def search_state(monkeypatch):
    """Мок indexer.search: настраиваемые точки (дефолт — низкий score top-1)."""
    state = {"points": make_points(top_score=0.5), "calls": []}

    def fake_search(vector, limit=5):
        state["calls"].append({"vector": vector, "limit": limit})
        return state["points"][:limit]

    monkeypatch.setattr(indexer, "search", fake_search)
    return state


@pytest.fixture
def fixed_crag_params(monkeypatch):
    """Фиксированные порог/top_k: тесты не зависят от содержимого config.yaml."""
    monkeypatch.setattr(crag_module, "crag_threshold", lambda: THRESHOLD)
    monkeypatch.setattr(crag_module, "crag_top_k", lambda: TOP_K)
    monkeypatch.setattr(rewrite_module, "threshold_chars", lambda: THRESHOLD_CHARS)


@pytest.fixture
def llm_calls(monkeypatch):
    """Мок LLM-вызова expand_query: requests.post + llm.chat_url из фейковых настроек."""
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": EXPANDED}}]}

    def fake_post(url, json=None, timeout=None):
        calls.append({"url": url, "body": json, "timeout": timeout})
        return FakeResponse()

    monkeypatch.setattr(crag_module.requests_lib, "post", fake_post)
    fake_settings = SimpleNamespace(
        llm=SimpleNamespace(
            model="test-model",
            chat_url="http://mock-llm/v1/chat/completions",
            max_tokens=512,
        )
    )
    monkeypatch.setattr(crag_module, "load_settings", lambda: fake_settings)
    return calls


# --- Сценарий 1: высокая уверенность top-1 -> один раунд ------------------------


def test_high_score_top1_single_round(
    embed_calls, search_state, fixed_crag_params, llm_calls
):
    """score top-1 >= порога (0.75) -> 1-й раунд как есть, queries=[query]."""
    search_state["points"] = make_points(top_score=0.9)
    result = crag_module.search("как настроить qdrant")

    assert isinstance(result, SearchResult)
    assert len(result.found) == 3
    assert result.queries == ["как настроить qdrant"]
    assert len(search_state["calls"]) == 1  # dense вызван один раз
    assert search_state["calls"][0]["limit"] == 8  # дефолтный limit 1-го раунда
    assert llm_calls == []  # LLM не вызывался


# --- Сценарий 2: низкая уверенность, короткий запрос -> top_k++ -----------------


def test_low_score_short_query_second_round_top_k(
    embed_calls, search_state, fixed_crag_params, llm_calls
):
    """score < порога, короткий запрос -> 2-й раунд с crag.top_k, без LLM."""
    result = crag_module.search("вопрос про чанкер")

    assert len(search_state["calls"]) == 2  # два dense-вызова
    assert search_state["calls"][0]["limit"] == 8
    assert search_state["calls"][1]["limit"] == TOP_K  # top_k 2-го раунда
    assert embed_calls == [["вопрос про чанкер"], ["вопрос про чанкер"]]
    assert llm_calls == []  # расширение LLM не нужно
    assert result.queries == ["вопрос про чанкер"]  # запрос не менялся
    assert len(result.found) == 3


# --- Сценарий 3: низкая уверенность, длинный запрос -> LLM expansion ------------


def test_low_score_long_query_expanded_via_llm(
    embed_calls, search_state, fixed_crag_params, llm_calls
):
    """score < порога, len > threshold_chars -> dense по расширенному запросу."""
    long_query = "очень длинный вопрос про устройство института " * 60
    assert len(long_query) > THRESHOLD_CHARS

    result = crag_module.search(long_query)

    assert len(llm_calls) == 1  # ровно один LLM-вызов расширения
    assert llm_calls[0]["url"] == "http://mock-llm/v1/chat/completions"
    assert long_query in llm_calls[0]["body"]["messages"][0]["content"]
    assert llm_calls[0]["body"]["temperature"] == 0
    assert llm_calls[0]["body"]["seed"] == 1
    assert llm_calls[0]["body"]["think"] is False
    # 2-й dense-раунд: расширенный запрос, top_k = crag.top_k
    assert search_state["calls"][1]["limit"] == TOP_K
    assert embed_calls[1] == [EXPANDED]
    assert result.queries == [long_query, EXPANDED]
    assert len(result.found) == 3


# --- Сценарий 4: пустой 2-й раунд -> вернуть 1-й --------------------------------


def test_empty_second_round_returns_first(embed_calls, fixed_crag_params, llm_calls, monkeypatch):
    """2-й раунд пуст -> результат 1-го (не ухудшать), queries=[query]."""
    first_points = make_points(top_score=0.5)
    calls = []

    def fake_search(vector, limit=5):
        calls.append({"vector": vector, "limit": limit})
        return first_points[:limit] if len(calls) == 1 else []

    monkeypatch.setattr(indexer, "search", fake_search)
    result = crag_module.search("вопрос")

    assert len(calls) == 2
    assert len(result.found) == 3  # выдача 1-го раунда
    assert result.found[0].score == pytest.approx(0.5)
    assert result.queries == ["вопрос"]
    assert llm_calls == []  # короткий запрос — без LLM


# --- Граничные случаи: 2-й раунд не запускается ---------------------------------


def test_empty_first_round_no_second_round(
    embed_calls, search_state, fixed_crag_params, llm_calls
):
    """Пустая выдача 1-го раунда -> без 2-го (found=[] — отказ ТЗ)."""
    search_state["points"] = []
    result = crag_module.search("абракадабра")

    assert len(search_state["calls"]) == 1
    assert result.found == []
    assert result.queries == ["абракадабра"]


def test_negative_score_no_second_round(
    embed_calls, search_state, fixed_crag_params, llm_calls
):
    """score top-1 < 0 — защита от некорректного скоринга, 2-й не срабатывает."""
    search_state["points"] = make_points(top_score=-0.1)
    result = crag_module.search("вопрос")

    assert len(search_state["calls"]) == 1
    assert result.queries == ["вопрос"]
    assert llm_calls == []


# --- Параметры из config.yaml: чтение и дефолты ---------------------------------


def test_crag_params_read_from_config(monkeypatch, tmp_path):
    """Секция crag в config.yaml читается (threshold/top_k)."""
    config = tmp_path / "config.yaml"
    config.write_text("crag:\n  threshold: 0.5\n  top_k: 7\n", encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))

    assert crag_module.crag_threshold() == 0.5
    assert crag_module.crag_top_k() == 7


def test_crag_invalid_params_fall_to_defaults(monkeypatch, tmp_path):
    """Некорректные значения (не float/int, <= 0) -> дефолты 0.75 / 20."""
    config = tmp_path / "config.yaml"
    config.write_text("crag:\n  threshold: -1\n  top_k: 0\n", encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))

    assert crag_module.crag_threshold() == crag_module.DEFAULT_CRAG_THRESHOLD
    assert crag_module.crag_top_k() == crag_module.DEFAULT_CRAG_TOP_K


def test_crag_defaults_when_config_missing(monkeypatch):
    """Конфиг недоступен -> ConfigError глотается, дефолты (не падать)."""
    monkeypatch.setattr(settings_module, "CONFIG_PATH", "/nonexistent/config.yaml")

    assert crag_module.crag_threshold() == crag_module.DEFAULT_CRAG_THRESHOLD
    assert crag_module.crag_top_k() == crag_module.DEFAULT_CRAG_TOP_K


# --- Параметр crag.hybrid_threshold (ToDo-17/01) ---------------------------------


def test_hybrid_threshold_read_from_config(monkeypatch, tmp_path):
    """Секция crag.hybrid_threshold читается (RRF-шкала, ToDo-17/01)."""
    config = tmp_path / "config.yaml"
    config.write_text("crag:\n  hybrid_threshold: 0.1\n", encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))

    assert crag_module.crag_hybrid_threshold() == 0.1


def test_hybrid_threshold_missing_section_defaults_to_zero(monkeypatch, tmp_path):
    """Секция crag.hybrid_threshold отсутствует -> 0.0 (2-й раунд выключен)."""
    config = tmp_path / "config.yaml"
    config.write_text("crag:\n  threshold: 0.75\n", encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))

    assert crag_module.crag_hybrid_threshold() == 0.0


@pytest.mark.parametrize("bad", ["abc", -1, "None"])
def test_hybrid_threshold_invalid_values_fall_to_zero(monkeypatch, tmp_path, bad):
    """Некорректные значения (строка / -1 / None) -> 0.0, не падать."""
    config = tmp_path / "config.yaml"
    config.write_text(f"crag:\n  hybrid_threshold: {bad}\n", encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))

    assert crag_module.crag_hybrid_threshold() == (
        crag_module.DEFAULT_CRAG_HYBRID_THRESHOLD
    )
    assert crag_module.crag_hybrid_threshold() == 0.0


# --- Единая точка: retrieval.search делегирует crag.search (дефолт ADR-015) -----


def test_retrieval_search_delegates_to_crag(
    monkeypatch, embed_calls, search_state, fixed_crag_params
):
    """retrieval.search — единая точка входа (ADR-015): дефолтный режим `crag`
    (env SEARCH_MODE не задан) -> вызывается crag.search, limit доходит."""
    monkeypatch.delenv("SEARCH_MODE", raising=False)
    result = retrieval_package.search("вопрос", limit=3)

    assert isinstance(result, SearchResult)
    # 1-й раунд прошёл с переданным limit, 2-й — с crag.top_k (низкий score top-1)
    assert search_state["calls"][0]["limit"] == 3
    assert search_state["calls"][1]["limit"] == TOP_K

