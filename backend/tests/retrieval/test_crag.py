"""Тесты варианта crag — двухраундовый поиск по порогу уверенности top-1.

Запуск из корня репозитория: python -m pytest backend/tests/retrieval/test_crag.py -v

round1 и round2 — `dense.search` (Cosine, ToDo-19: ADR-016 — round2 = dense,
единая шкала `Found.score`; ToDo-17 round1=fusion провален — 85 correct vs 96
у crag-dense, ToDo-18 round2=fusion роста не дал — 96 == 96). Триггер 2-го
раунда — `crag_threshold()` (Cosine-шкала, ToDo-18/01). `fusion.fuse` из crag
не вызывается (импорт убран в ToDo-19) — тестируется отдельно в test_fusion.py
для `SEARCH_MODE=hybrid`. Тесты поведения `search` мокают `dense.search` (на
модуле `retrieval.dense` — импорт в crag.search ленивый) и `expand_query`:
реальных Ollama/Qdrant, сети и indexer нет. Контракт (ToDo-19):
1. Cosine-score top-1 >= crag.threshold (0.75) -> один раунд, queries = [query];
2. score < порога, короткий запрос -> 2-й раунд dense.search(query,
   limit=crag.top_k), без LLM, queries = [query];
3. score < порога, длинный запрос (len > rewrite.threshold_chars) -> 2-й раунд
   dense.search(expanded, limit=crag.top_k), queries = [query, expanded];
4. пустой 2-й раунд -> возвращается 1-й (не ухудшать), queries = [query];
5. пустой 1-й раунд -> без 2-го, queries = [query];
6. триггер только по crag_threshold (Cosine); crag_hybrid_threshold убран;
   fusion из crag не вызывается.
Граничное: score top-1 < 0 — защита от некорректного скоринга, 2-й не
запускается.

ToDo-21 (семантика limit): round2 возвращает пул crag.top_k кандидатов,
но SearchResult.found усекается до crag_context_chunks(limit) — дефолт
= limit (config.yaml crag.context_chunks переопределяет). limit значит
«чанков в промпт» во всех режимах (ADR-016); сценарии усечения:
- context_chunks = limit (дефолт): round2 20 -> found = limit (8);
- context_chunks = 12 (config): round2 20 -> found 12;
- context_chunks < limit: усечение до context_chunks (меньше, чем просили);
- context_chunks > top_k: found <= top_k (нельзя усечь до большего, чем есть);
- context_chunks некорректный (<= 0 / не int) -> дефолт limit;
- порог не сработал -> round1 без усечения (limit чанков).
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

# Минимальный валидный конфиг (обязательные секции Settings, ToDo-22):
# секции crag/hybrid/rewrite опциональны — дописываются в сценариях.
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

# Тестовый порог на Cosine-шкале (round1=dense): top-1 score 0.82 >= порога —
# один раунд; 0.5 < порога — второй раунд.
CRAG_THRESHOLD = 0.75
TOP_K = 20
THRESHOLD_CHARS = 2000
EXPANDED = "институт плоской космологии основание Квадратов 1889"


def make_found(n: int = 3, top_score: float = 0.82):
    """Found-чанки с убывающими Cosine-скорами — как в выдаче dense.search."""
    return [
        Found(
            file=f"01_obzor/doc{i}.md",
            text=f"Содержимое чанка {i}",
            score=round(top_score - 0.01 * i, 4),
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
    """Фиксированные порог/top_k/context_chunks/threshold_chars: тесты не
    зависят от config.yaml (crag_context_chunks мокается на дефолт = limit)."""
    monkeypatch.setattr(crag_module, "crag_threshold", lambda: CRAG_THRESHOLD)
    monkeypatch.setattr(crag_module, "crag_top_k", lambda: TOP_K)
    monkeypatch.setattr(
        crag_module, "crag_context_chunks", lambda limit: limit
    )
    monkeypatch.setattr(rewrite_module, "threshold_chars", lambda: THRESHOLD_CHARS)


@pytest.fixture
def dense_state(monkeypatch):
    """Мок dense.search (round1 + round2, ToDo-19): очередь результатов +
    записи вызовов.

    Настраивается списком SearchResult в state["results"]: k-й вызов возвращает
    k-й элемент (последний элемент переиспользуется, при пустом списке —
    пустая выдача). queries всегда [query] вызова — как в реальном dense.search.
    """
    state = {"results": [], "calls": []}

    def fake_search(query, limit=8):
        state["calls"].append({"query": query, "limit": limit})
        idx = min(len(state["calls"]) - 1, max(len(state["results"]) - 1, 0))
        found = state["results"][idx].found if state["results"] else []
        return SearchResult(found=list(found), queries=[query])

    monkeypatch.setattr(dense_module, "search", fake_search)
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
    """Шпионы indexer.embed/search/search_hybrid: crag после ToDo-19 зовёт
    только dense.search (замокан) — любое обращение к indexer фиксируется."""
    calls = {"indexer.embed": [], "indexer.search": [], "indexer.search_hybrid": []}

    def spy(name):
        def record(*args, **kwargs):
            calls[name].append({"args": args, "kwargs": kwargs})
            return []

        return record

    monkeypatch.setattr(indexer, "embed", spy("indexer.embed"))
    monkeypatch.setattr(indexer, "search", spy("indexer.search"))
    monkeypatch.setattr(indexer, "search_hybrid", spy("indexer.search_hybrid"))
    return calls


# --- Сценарий 1: порог не сработал (high confidence) -> один раунд --------------


def test_high_score_top1_single_round(
    dense_state, fixed_crag_params, expand_calls, forbidden_calls
):
    """Cosine-score top-1 >= crag_threshold -> 1-й раунд как есть, queries=[query],
    dense.search 1 вызов (limit = дефолтные 8), round2 не стартовал."""
    first = SearchResult(found=make_found(top_score=0.82), queries=["q"])
    dense_state["results"] = [first]
    result = crag_module.search("как настроить qdrant")

    assert isinstance(result, SearchResult)
    assert result.found == first.found
    assert result.queries == ["как настроить qdrant"]
    assert len(dense_state["calls"]) == 1  # round1 — ровно один вызов
    assert dense_state["calls"][0]["limit"] == 8  # дефолтный limit 1-го раунда
    assert expand_calls == []  # LLM-расширение не нужно
    assert all(v == [] for v in forbidden_calls.values())


# --- Сценарий 2: низкий Cosine, короткий запрос -> 2-й раунд с top_k -------------


def test_low_score_short_query_second_round_top_k(
    dense_state, fixed_crag_params, expand_calls, forbidden_calls
):
    """score < порога, len <= threshold_chars -> 2-й раунд dense.search(query,
    limit=crag.top_k), без LLM, queries=[query]; found усечён до limit
    (дефолт context_chunks = limit, ToDo-21)."""
    dense_state["results"] = [
        SearchResult(found=make_found(20, top_score=0.5), queries=["q"]),
        SearchResult(found=make_found(20, top_score=0.82), queries=["q"]),
    ]
    result = crag_module.search("вопрос про чанкер", limit=8)

    assert len(dense_state["calls"]) == 2  # round1 + round2
    assert dense_state["calls"][0]["limit"] == 8  # round1 с переданным limit
    assert dense_state["calls"][1]["limit"] == TOP_K  # top_k пула round2
    assert dense_state["calls"][1]["query"] == "вопрос про чанкер"
    assert expand_calls == []  # короткий запрос — расширение не нужно
    assert result.queries == ["вопрос про чанкер"]  # запрос не менялся
    assert len(result.found) == 8  # усечение до limit (context_chunks = limit)
    assert result.found[0].score == pytest.approx(0.82)
    assert result.found[-1].score == pytest.approx(0.75)  # 0.82 - 0.01*7
    assert all(v == [] for v in forbidden_calls.values())


# --- Сценарий 3: низкий Cosine, длинный запрос -> LLM expansion ------------------


def test_low_score_long_query_expanded_via_llm(
    dense_state, fixed_crag_params, expand_calls, forbidden_calls
):
    """score < порога, len > threshold_chars -> 2-й раунд dense.search(expanded,
    limit=crag.top_k), queries=[query, expanded]; found усечён до limit
    (дефолт context_chunks = limit, ToDo-21)."""
    long_query = "очень длинный вопрос про устройство института " * 60
    assert len(long_query) > THRESHOLD_CHARS

    dense_state["results"] = [
        SearchResult(found=make_found(20, top_score=0.5), queries=["q"]),
        SearchResult(found=make_found(20, top_score=0.82), queries=["q"]),
    ]
    result = crag_module.search(long_query, limit=8)

    assert expand_calls == [long_query]  # ровно одно расширение
    assert len(dense_state["calls"]) == 2  # round1 + round2
    assert dense_state["calls"][1]["query"] == EXPANDED
    assert dense_state["calls"][1]["limit"] == TOP_K
    assert result.queries == [long_query, EXPANDED]
    assert len(result.found) == 8  # усечение до limit (context_chunks = limit)
    assert all(v == [] for v in forbidden_calls.values())


# --- Сценарий 4: пустой 2-й раунд -> вернуть 1-й --------------------------------


def test_empty_second_round_returns_first(
    dense_state, fixed_crag_params, expand_calls
):
    """2-й раунд пуст -> результат 1-го (не ухудшать), queries=[query]."""
    first = SearchResult(found=make_found(top_score=0.5), queries=["q"])
    dense_state["results"] = [
        first,
        SearchResult(found=[], queries=["q"]),
    ]
    result = crag_module.search("вопрос")

    assert len(dense_state["calls"]) == 2  # round1 + round2
    assert len(result.found) == 3  # выдача 1-го раунда
    assert result.found[0].score == pytest.approx(0.5)
    assert result.queries == ["вопрос"]
    assert expand_calls == []  # короткий запрос — без LLM


# --- Сценарий 5: пустой 1-й раунд -> без 2-го -----------------------------------


def test_empty_first_round_no_second_round(dense_state, fixed_crag_params, expand_calls):
    """Пустая выдача 1-го раунда -> без 2-го (found=[] — отказ ТЗ)."""
    dense_state["results"] = [SearchResult(found=[], queries=["q"])]
    result = crag_module.search("абракадабра")

    assert len(dense_state["calls"]) == 1
    assert result.found == []
    assert result.queries == ["абракадабра"]


# --- Сценарий 6: триггер по crag_threshold (Cosine), fusion не вызывается --------


def test_trigger_uses_crag_threshold_not_hybrid(
    monkeypatch, tmp_path, dense_state, expand_calls
):
    """Триггер 2-го раунда — только crag_threshold() (Cosine):
    threshold из конфига; crag_hybrid_threshold удалён (ToDo-17 провален,
    ToDo-18/01); fusion.fuse из crag.search не вызывается (импорт убран,
    ToDo-19 — round2 = dense.search)."""
    config = tmp_path / "config.yaml"
    config.write_text(
        VALID_CONFIG + "crag:\n  threshold: 0.9\n", encoding="utf-8"
    )
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()
    assert crag_module.crag_threshold() == 0.9
    assert not hasattr(crag_module, "crag_hybrid_threshold")
    assert not hasattr(crag_module, "DEFAULT_CRAG_HYBRID_THRESHOLD")
    # round2 = dense.search: fusion в crag.search не импортируется и не зовётся
    fusion_spy_calls = []
    monkeypatch.setattr(
        fusion_module,
        "fuse",
        lambda *args, **kwargs: fusion_spy_calls.append({"args": args, "kwargs": kwargs}),
    )

    # score 0.5 < 0.9 -> 2-й раунд (dense); 0.95 >= 0.9 -> один раунд
    dense_state["results"] = [
        SearchResult(found=make_found(top_score=0.5), queries=["q"]),
        SearchResult(found=make_found(top_score=0.82), queries=["q"]),
    ]
    low = crag_module.search("вопрос")

    assert len(dense_state["calls"]) == 2  # round1 + round2 (dense)
    assert dense_state["calls"][1]["limit"] == crag_module.crag_top_k()
    assert fusion_spy_calls == []  # fusion.fuse из crag не вызывался
    assert low.queries == ["вопрос"]
    assert len(low.found) == 3
    assert expand_calls == []

    dense_state["results"] = [
        SearchResult(found=make_found(top_score=0.95), queries=["q"])
    ]
    high = crag_module.search("вопрос")

    assert len(dense_state["calls"]) == 3  # round2 не запускался (0.95 >= 0.9)
    assert high.queries == ["вопрос"]
    assert len(high.found) == 3


# --- Граничный случай: score top-1 < 0 — защита от некорректного скоринга --------


def test_negative_score_no_second_round(dense_state, fixed_crag_params, expand_calls):
    """score top-1 < 0 — защита от сбоя скоринга Qdrant, 2-й не срабатывает."""
    dense_state["results"] = [
        SearchResult(found=make_found(top_score=-0.001), queries=["q"])
    ]
    result = crag_module.search("вопрос")

    assert len(dense_state["calls"]) == 1
    assert result.queries == ["вопрос"]
    assert expand_calls == []


# --- Параметры из config.yaml: чтение, дефолты, fail-fast (ToDo-22) --------------


def test_crag_params_read_from_config(monkeypatch, tmp_path):
    """Секция crag в config.yaml читается (threshold/top_k) через Settings."""
    config = tmp_path / "config.yaml"
    config.write_text(
        VALID_CONFIG + "crag:\n  threshold: 0.5\n  top_k: 7\n", encoding="utf-8"
    )
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()

    assert crag_module.crag_threshold() == 0.5
    assert crag_module.crag_top_k() == 7


def test_crag_invalid_params_raise_config_error(monkeypatch, tmp_path):
    """Некорректные значения (<= 0) -> ConfigError (fail-fast, ToDo-22),
    а не молчаливый дефолт: опечатка в config.yaml видна при старте backend."""
    config = tmp_path / "config.yaml"
    config.write_text(
        VALID_CONFIG + "crag:\n  threshold: -1\n  top_k: 0\n", encoding="utf-8"
    )
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()

    with pytest.raises(settings_module.ConfigError):
        crag_module.crag_threshold()


def test_crag_defaults_when_section_missing(monkeypatch, tmp_path):
    """Секции crag нет в валидном конфиге -> дефолты 0.75 / 20 (Settings)."""
    config = tmp_path / "config.yaml"
    config.write_text(VALID_CONFIG, encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()

    assert crag_module.crag_threshold() == crag_module.DEFAULT_CRAG_THRESHOLD
    assert crag_module.crag_top_k() == crag_module.DEFAULT_CRAG_TOP_K


def test_crag_defaults_when_config_file_missing(monkeypatch):
    """Файл конфига отсутствует -> ConfigError из load_settings (fail-fast):
    чтение параметров больше не глотает ошибку отсутствия конфига (ToDo-22)."""
    monkeypatch.setattr(
        settings_module, "CONFIG_PATH", "/nonexistent/config.yaml"
    )
    settings_module.reset_settings_cache()

    with pytest.raises(settings_module.ConfigError):
        crag_module.crag_threshold()


# --- Единая точка: retrieval.search делегирует crag.search (дефолт ADR-015) -----


def test_retrieval_search_delegates_to_crag(
    monkeypatch, dense_state, fixed_crag_params
):
    """retrieval.search — единая точка входа (ADR-015): дефолтный режим `crag`
    (env SEARCH_MODE не задан) -> вызывается crag.search, limit доходит,
    round2 (dense.search) идёт с crag.top_k (низкий Cosine score top-1),
    found усечён до limit (context_chunks = limit, ToDo-21)."""
    monkeypatch.delenv("SEARCH_MODE", raising=False)
    dense_state["results"] = [
        SearchResult(found=make_found(20, top_score=0.5), queries=["q"]),
        SearchResult(found=make_found(20, top_score=0.82), queries=["q"]),
    ]
    result = retrieval_package.search("вопрос", limit=3)

    assert isinstance(result, SearchResult)
    # 1-й раунд прошёл с переданным limit, 2-й — с crag.top_k
    assert dense_state["calls"][0]["limit"] == 3
    assert dense_state["calls"][1]["limit"] == TOP_K
    assert result.queries == ["вопрос"]
    assert len(result.found) == 3  # усечение до limit (context_chunks = limit)


# --- context_chunks: усечение found после round2 (ToDo-21) -----------------------


def test_context_chunks_from_config_overrides_limit(monkeypatch, tmp_path):
    """crag.context_chunks из config.yaml переопределяет limit (12 > 8):
    round2 возвращает 20, found усечён до 12."""
    config = tmp_path / "config.yaml"
    config.write_text(
        VALID_CONFIG
        + "crag:\n  threshold: 0.75\n  top_k: 20\n  context_chunks: 12\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()

    assert crag_module.crag_context_chunks(8) == 12


def test_context_chunks_smaller_than_limit(monkeypatch, tmp_path):
    """crag.context_chunks < limit: усечение до context_chunks — меньше
    чанков, чем просили (допустимо)."""
    config = tmp_path / "config.yaml"
    config.write_text(
        VALID_CONFIG + "crag:\n  context_chunks: 4\n", encoding="utf-8"
    )
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()

    assert crag_module.crag_context_chunks(8) == 4


def test_context_chunks_invalid_raises_config_error(monkeypatch, tmp_path):
    """Некорректный context_chunks (<= 0 / не int) -> ConfigError (fail-fast,
    ToDo-22): вместо молчаливого дефолта опечатка видна при старте."""
    config = tmp_path / "config.yaml"
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    for bad in ("0", "-3", "abc"):
        config.write_text(
            VALID_CONFIG + f"crag:\n  context_chunks: {bad}\n", encoding="utf-8"
        )
        settings_module.reset_settings_cache()
        with pytest.raises(settings_module.ConfigError):
            crag_module.crag_context_chunks(8)


def test_context_chunks_missing_section_falls_to_limit(monkeypatch, tmp_path):
    """Секция crag / ключ context_chunks отсутствует -> дефолт limit."""
    config = tmp_path / "config.yaml"
    config.write_text(VALID_CONFIG, encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()
    assert crag_module.crag_context_chunks(8) == 8


def test_search_truncates_found_to_context_chunks(
    monkeypatch, dense_state, fixed_crag_params, expand_calls
):
    """Сценарий 2 (context_chunks = 12 в config): round2 возвращает пул
    top_k (20), found усечён до 12 — больше limit, но <= top_k."""
    monkeypatch.setattr(crag_module, "crag_context_chunks", lambda limit: 12)
    dense_state["results"] = [
        SearchResult(found=make_found(3, top_score=0.5), queries=["q"]),
        SearchResult(found=make_found(20, top_score=0.82), queries=["q"]),
    ]
    result = crag_module.search("вопрос", limit=8)

    assert len(dense_state["calls"]) == 2
    assert dense_state["calls"][1]["limit"] == TOP_K
    assert len(result.found) == 12  # context_chunks 12 > limit 8, <= top_k 20
    assert result.queries == ["вопрос"]


def test_search_context_chunks_below_limit(
    monkeypatch, dense_state, fixed_crag_params, expand_calls
):
    """Сценарий 3 (context_chunks < limit): усечение до context_chunks —
    в промпте меньше чанков, чем просили (допустимо)."""
    monkeypatch.setattr(crag_module, "crag_context_chunks", lambda limit: 5)
    dense_state["results"] = [
        SearchResult(found=make_found(8, top_score=0.5), queries=["q"]),
        SearchResult(found=make_found(20, top_score=0.82), queries=["q"]),
    ]
    result = crag_module.search("вопрос", limit=8)

    assert len(dense_state["calls"]) == 2
    assert len(result.found) == 5  # усечение до context_chunks 5 < limit 8
    assert result.queries == ["вопрос"]


def test_search_context_chunks_above_top_k_caps_at_pool(
    monkeypatch, dense_state, fixed_crag_params, expand_calls
):
    """Сценарий 4 (context_chunks > top_k): found не может быть больше пула
    round2 — len(found) <= top_k (min(context_chunks, len(second.found)))."""
    monkeypatch.setattr(crag_module, "crag_context_chunks", lambda limit: 30)
    dense_state["results"] = [
        SearchResult(found=make_found(3, top_score=0.5), queries=["q"]),
        SearchResult(found=make_found(20, top_score=0.82), queries=["q"]),
    ]
    result = crag_module.search("вопрос", limit=8)

    assert len(dense_state["calls"]) == 2
    assert dense_state["calls"][1]["limit"] == TOP_K
    assert len(result.found) == TOP_K  # пул round2 20 < context_chunks 30
    assert result.queries == ["вопрос"]


def test_search_no_truncation_when_threshold_not_triggered(
    monkeypatch, dense_state, fixed_crag_params, expand_calls
):
    """Сценарий 6 (порог не сработал): round1 как есть без усечения —
    found = limit чанков round1 (context_chunks не применяется)."""
    monkeypatch.setattr(crag_module, "crag_context_chunks", lambda limit: 5)
    dense_state["results"] = [
        SearchResult(found=make_found(8, top_score=0.82), queries=["q"])
    ]
    result = crag_module.search("вопрос", limit=8)

    assert len(dense_state["calls"]) == 1  # round2 не запускался
    assert len(result.found) == 8  # round1 без усечения (не 5)
    assert result.queries == ["вопрос"]
    assert expand_calls == []


def test_search_truncates_expanded_round_too(
    dense_state, fixed_crag_params, expand_calls
):
    """Длинный запрос: усечение found применяется и в ветке с LLM-расширением
    (context_chunks = limit по дефолту фикстуры)."""
    long_query = "очень длинный вопрос про устройство института " * 60
    dense_state["results"] = [
        SearchResult(found=make_found(3, top_score=0.5), queries=["q"]),
        SearchResult(found=make_found(20, top_score=0.82), queries=["q"]),
    ]
    result = crag_module.search(long_query, limit=8)

    assert expand_calls == [long_query]
    assert len(dense_state["calls"]) == 2
    assert result.queries == [long_query, EXPANDED]
    assert len(result.found) == 8  # усечение до limit (context_chunks = limit)


# --- ToDo-23 (ADR-017): сбой LLM-расширения не роняет запрос ---------------------


def test_expand_failure_degrades_to_first_round(
    dense_state, fixed_crag_params, monkeypatch
):
    """Ошибка LLM-расширения (сеть/HTTP/пустой ответ) -> результат round1,
    queries=[query], без 502/500 (ToDo-23, ADR-017)."""
    import requests as requests_lib

    def boom(query):
        raise requests_lib.exceptions.ConnectionError("mock llm down")

    monkeypatch.setattr(crag_module, "expand_query", boom)
    long_query = "очень длинный вопрос про устройство института " * 60
    first = SearchResult(found=make_found(5, top_score=0.5), queries=["q"])
    dense_state["results"] = [first]
    result = crag_module.search(long_query, limit=8)

    assert len(dense_state["calls"]) == 1  # round2 не запускался
    assert result.found == first.found
    assert result.queries == [long_query]


def test_expand_query_condenses_long_query_before_llm(monkeypatch, tmp_path):
    """expand_query сжимает длинный вход (CSV/дневник) до
    rewrite.question_max_chars перед LLM (ToDo-23, ADR-017)."""
    config = tmp_path / "config.yaml"
    config.write_text(
        VALID_CONFIG
        + "rewrite:\n  threshold_chars: 2000\n  question_max_chars: 300\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()
    captured = {}

    def fake_post(url, json=None, timeout=None, **kw):
        captured["content"] = json["messages"][0]["content"]
        return type(
            "R",
            (),
            {
                "raise_for_status": lambda self: None,
                "json": lambda self: {
                    "choices": [{"message": {"content": "расширенный запрос"}}]
                },
            },
        )()

    monkeypatch.setattr(crag_module.requests_lib, "post", fake_post)
    long_query = "Сколько ночей отработано?\n\n" + "строка дневника " * 5000
    assert crag_module.expand_query(long_query) == "расширенный запрос"
    assert len(captured["content"]) < 1500  # промпт + сжатый вопрос (<=300)
