"""Тесты варианта crag — двухраундовый поиск по порогу уверенности top-1.

Запуск из корня репозитория: python -m pytest backend/tests/retrieval/test_crag.py -v

round1 = `fusion.fuse` (dense + BM25 + server-side RRF, ToDo-17/02), триггер
2-го раунда — `crag_hybrid_threshold()` (RRF-шкала, ToDo-17/01). Тесты
поведения `search` мокают `fusion.fuse` (на модуле `retrieval.fusion` — импорт
в crag.search ленивый) и `expand_query`: реальных Ollama/Qdrant, сети и
indexer нет. Контракт (ToDo-17/02):
1. RRF-score top-1 >= crag.hybrid_threshold -> один раунд, queries = [query];
2. score < порога, короткий запрос -> 2-й раунд fuse(query, limit=crag.top_k),
   без LLM, queries = [query];
3. score < порога, длинный запрос (len > rewrite.threshold_chars) -> 2-й раунд
   fuse(expanded, limit=crag.top_k), queries = [query, expanded];
4. пустой 2-й раунд -> возвращается 1-й (не ухудшать), queries = [query];
5. пустой 1-й раунд -> без 2-го, queries = [query];
6. дефолт hybrid_threshold = 0.0 -> 2-й раунд не стартует (любой RRF > 0),
   crag = чистый hybrid до калибровки (ToDo-17/04).
Граничное: score top-1 < 0 — защита от некорректного скоринга, 2-й не
запускается; dense.search из crag.search больше не вызывается.
"""
import os
import sys

import pytest

BACKEND_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import retrieval as retrieval_package  # noqa: E402
import settings as settings_module  # noqa: E402
import vector_db.indexer as indexer  # noqa: E402
from retrieval import Found, SearchResult  # noqa: E402
from retrieval import crag as crag_module  # noqa: E402
from retrieval import dense as dense_module  # noqa: E402
from retrieval import fusion as fusion_module  # noqa: E402
from retrieval import rewrite as rewrite_module  # noqa: E402

# Тестовый порог на RRF-шкале: top-1 score 0.0327 (2/(60+1)) >= порога —
# один раунд; 0.005 < порога — второй раунд.
HYBRID_THRESHOLD = 0.01
TOP_K = 20
THRESHOLD_CHARS = 2000
EXPANDED = "институт плоской космологии основание Квадратов 1889"


def make_found(n: int = 3, top_score: float = 0.0327):
    """Found-чанки с убывающими RRF-скорами — как в выдаче fuse после RRF."""
    return [
        Found(
            file=f"01_obzor/doc{i}.md",
            text=f"Содержимое чанка {i}",
            score=round(top_score - 0.001 * i, 4),
            header=f"Заголовок {i}",
            metadata={
                "path": f"01_obzor/doc{i}.md",
                "header": f"Заголовок {i}",
                "chunk_idx": i,
                "file_hash": "abc",
            },
        )
        for i in range(n)
    ]


@pytest.fixture
def fixed_crag_params(monkeypatch):
    """Фиксированные порог/top_k/threshold_chars: тесты не зависят от config.yaml.

    crag_hybrid_threshold НЕ фиксирован в сценарии 6 — там он читается
    из конфига (дефолт 0.0 без секции crag.hybrid_threshold).
    """
    monkeypatch.setattr(crag_module, "crag_hybrid_threshold", lambda: HYBRID_THRESHOLD)
    monkeypatch.setattr(crag_module, "crag_top_k", lambda: TOP_K)
    monkeypatch.setattr(rewrite_module, "threshold_chars", lambda: THRESHOLD_CHARS)


@pytest.fixture
def fusion_state(monkeypatch):
    """Мок fusion.fuse (round1, ToDo-17/02): очередь результатов + записи вызовов.

    Настраивается списком SearchResult в state["results"]: k-й вызов возвращает
    k-й элемент (последний элемент переиспользуется, при пустом списке —
    пустая выдача). queries всегда [query] вызова — как в реальном fuse.
    """
    state = {"results": [], "calls": []}

    def fake_fuse(query, limit=8):
        state["calls"].append({"query": query, "limit": limit})
        idx = min(len(state["calls"]) - 1, max(len(state["results"]) - 1, 0))
        found = state["results"][idx].found if state["results"] else []
        return SearchResult(found=list(found), queries=[query])

    monkeypatch.setattr(fusion_module, "fuse", fake_fuse)
    return state


@pytest.fixture
def expand_calls(monkeypatch):
    """Мок crag.expand_query: записи запросов + фиксированное расширение."""
    calls = []

    def fake_expand(query):
        calls.append(query)
        return EXPANDED

    monkeypatch.setattr(crag_module, "expand_query", fake_expand)
    return calls


@pytest.fixture
def forbidden_calls(monkeypatch):
    """Шпионы dense.search и indexer.embed/search/search_hybrid: crag после
    ToDo-17/02 зовёт только fusion.fuse — любое обращение фиксируется."""
    calls = {"dense.search": [], "indexer.embed": [], "indexer.search": [],
             "indexer.search_hybrid": []}

    def spy(name):
        def record(*args, **kwargs):
            calls[name].append({"args": args, "kwargs": kwargs})
            return []

        return record

    monkeypatch.setattr(dense_module, "search", spy("dense.search"))
    monkeypatch.setattr(indexer, "embed", spy("indexer.embed"))
    monkeypatch.setattr(indexer, "search", spy("indexer.search"))
    monkeypatch.setattr(indexer, "search_hybrid", spy("indexer.search_hybrid"))
    return calls


# --- Сценарий 1: порог не сработал (high confidence) -> один раунд --------------


def test_high_score_top1_single_round(
    fusion_state, fixed_crag_params, expand_calls, forbidden_calls
):
    """RRF-score top-1 >= hybrid_threshold -> 1-й раунд как есть, queries=[query],
    fuse вызван 1 раз (round1 limit = дефолтные 8)."""
    first = SearchResult(found=make_found(top_score=0.0327), queries=["q"])
    fusion_state["results"] = [first]
    result = crag_module.search("как настроить qdrant")

    assert isinstance(result, SearchResult)
    assert result.found == first.found
    assert result.queries == ["как настроить qdrant"]
    assert len(fusion_state["calls"]) == 1  # fuse — ровно один вызов
    assert fusion_state["calls"][0]["limit"] == 8  # дефолтный limit 1-го раунда
    assert expand_calls == []  # LLM-расширение не нужно
    assert all(v == [] for v in forbidden_calls.values())


# --- Сценарий 2: низкий score, короткий запрос -> 2-й раунд с top_k -------------


def test_low_score_short_query_second_round_top_k(
    fusion_state, fixed_crag_params, expand_calls, forbidden_calls
):
    """score < порога, len <= threshold_chars -> 2-й раунд fuse(query,
    limit=crag.top_k), без LLM, queries=[query]."""
    fusion_state["results"] = [
        SearchResult(found=make_found(top_score=0.005), queries=["q"]),
        SearchResult(found=make_found(top_score=0.0327), queries=["q"]),
    ]
    result = crag_module.search("вопрос про чанкер")

    assert len(fusion_state["calls"]) == 2  # round1 + round2
    assert fusion_state["calls"][0]["limit"] == 8
    assert fusion_state["calls"][1]["limit"] == TOP_K  # top_k 2-го раунда
    assert fusion_state["calls"][1]["query"] == "вопрос про чанкер"
    assert expand_calls == []  # короткий запрос — расширение не нужно
    assert result.queries == ["вопрос про чанкер"]  # запрос не менялся
    assert len(result.found) == 3
    assert all(v == [] for v in forbidden_calls.values())


# --- Сценарий 3: низкий score, длинный запрос -> LLM expansion ------------------


def test_low_score_long_query_expanded_via_llm(
    fusion_state, fixed_crag_params, expand_calls, forbidden_calls
):
    """score < порога, len > threshold_chars -> 2-й раунд fuse(expanded,
    limit=crag.top_k), queries=[query, expanded]."""
    long_query = "очень длинный вопрос про устройство института " * 60
    assert len(long_query) > THRESHOLD_CHARS

    fusion_state["results"] = [
        SearchResult(found=make_found(top_score=0.005), queries=["q"]),
        SearchResult(found=make_found(top_score=0.0327), queries=["q"]),
    ]
    result = crag_module.search(long_query)

    assert expand_calls == [long_query]  # ровно одно расширение
    assert len(fusion_state["calls"]) == 2
    assert fusion_state["calls"][1]["query"] == EXPANDED
    assert fusion_state["calls"][1]["limit"] == TOP_K
    assert result.queries == [long_query, EXPANDED]
    assert len(result.found) == 3
    assert all(v == [] for v in forbidden_calls.values())


# --- Сценарий 4: пустой 2-й раунд -> вернуть 1-й --------------------------------


def test_empty_second_round_returns_first(
    fusion_state, fixed_crag_params, expand_calls
):
    """2-й раунд пуст -> результат 1-го (не ухудшать), queries=[query]."""
    first = SearchResult(found=make_found(top_score=0.005), queries=["q"])
    fusion_state["results"] = [first, SearchResult(found=[], queries=["q"])]
    result = crag_module.search("вопрос")

    assert len(fusion_state["calls"]) == 2
    assert len(result.found) == 3  # выдача 1-го раунда
    assert result.found[0].score == pytest.approx(0.005)
    assert result.queries == ["вопрос"]
    assert expand_calls == []  # короткий запрос — без LLM


# --- Сценарий 5: пустой 1-й раунд -> без 2-го -----------------------------------


def test_empty_first_round_no_second_round(fusion_state, fixed_crag_params, expand_calls):
    """Пустая выдача 1-го раунда -> без 2-го (found=[] — отказ ТЗ)."""
    fusion_state["results"] = [SearchResult(found=[], queries=["q"])]
    result = crag_module.search("абракадабра")

    assert len(fusion_state["calls"]) == 1
    assert result.found == []
    assert result.queries == ["абракадабра"]


# --- Сценарий 6: дефолт hybrid_threshold = 0.0 -> 2-й раунд не стартует ----------


def test_default_hybrid_threshold_zero_no_second_round(
    monkeypatch, tmp_path, fusion_state, expand_calls
):
    """Дефолт crag.hybrid_threshold = 0.0 (секции нет): любой RRF-score > 0
    проходит порог -> 2-й раунд не стартует (crag = чистый hybrid до
    калибровки, ToDo-17/04). crag_hybrid_threshold здесь не мокан — читается
    из config.yaml."""
    config = tmp_path / "config.yaml"
    config.write_text("crag:\n  threshold: 0.75\n", encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    assert crag_module.crag_hybrid_threshold() == 0.0

    fusion_state["results"] = [
        SearchResult(found=make_found(top_score=0.0327), queries=["q"])
    ]
    result = crag_module.search("вопрос")

    assert len(fusion_state["calls"]) == 1  # только round1
    assert result.queries == ["вопрос"]
    assert len(result.found) == 3
    assert expand_calls == []


# --- Граничный случай: score top-1 < 0 — защита от некорректного скоринга --------


def test_negative_score_no_second_round(fusion_state, fixed_crag_params, expand_calls):
    """score top-1 < 0 — защита от сбоя скоринга Qdrant, 2-й не срабатывает."""
    fusion_state["results"] = [
        SearchResult(found=make_found(top_score=-0.001), queries=["q"])
    ]
    result = crag_module.search("вопрос")

    assert len(fusion_state["calls"]) == 1
    assert result.queries == ["вопрос"]
    assert expand_calls == []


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
    monkeypatch, fusion_state, fixed_crag_params
):
    """retrieval.search — единая точка входа (ADR-015): дефолтный режим `crag`
    (env SEARCH_MODE не задан) -> вызывается crag.search, limit доходит,
    round2 идёт с crag.top_k (низкий score top-1)."""
    monkeypatch.delenv("SEARCH_MODE", raising=False)
    fusion_state["results"] = [
        SearchResult(found=make_found(top_score=0.005), queries=["q"]),
        SearchResult(found=make_found(top_score=0.0327), queries=["q"]),
    ]
    result = retrieval_package.search("вопрос", limit=3)

    assert isinstance(result, SearchResult)
    # 1-й раунд прошёл с переданным limit, 2-й — с crag.top_k
    assert fusion_state["calls"][0]["limit"] == 3
    assert fusion_state["calls"][1]["limit"] == TOP_K
    assert result.queries == ["вопрос"]
