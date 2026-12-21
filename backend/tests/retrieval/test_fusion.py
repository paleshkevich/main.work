"""Тесты варианта hybrid — dense (BGE-M3) + BM25 + RRF (ToDo-13/05).

Запуск из корня репозитория: python -m pytest backend/tests/retrieval/test_fusion.py -v

indexer.embed, indexer.search_hybrid, indexer._get_client мокаются: реальных
Ollama/Qdrant и сети нет. Проверяется контракт ToDo-13/05:
1. выдача search_hybrid маппится в Found в порядке убывания score (RRF-score
   от Qdrant), поля file/text/score/header/metadata — из payload точки;
2. queries == [query] (гибрид не переписывает запрос);
3. усечение до limit (top_n=8);
4. пустая выдача -> found=[], queries=[query];
5. embed вызывается с [query], вектор уходит в search_hybrid;
6. search_hybrid -> client.query_points: prefetch из двух Prefetch (dense
   без using; bm25 по MatchText на content), query=FusionQuery(Fusion.RRF),
   limit = dense_limit + bm25_limit, using отсутствует;
7. ensure_payload_index идемпотентен (payload_schema проверяется до
   create_payload_index);
8. ошибки: EmbeddingError/RequestException пробрасываются как есть, ошибки
   search_hybrid -> RetrievalError;
9. retrieval.search делегирует fusion.fuse при SEARCH_MODE=hybrid (дефолт
   диспетчера — crag, ADR-015; limit доходит до усечения).
"""
import os
import sys
from types import SimpleNamespace

import pytest
import requests as requests_lib
from qdrant_client.models import Fusion, FusionQuery, PayloadSchemaType, Prefetch

BACKEND_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import retrieval as retrieval_package  # noqa: E402
import settings as settings_module  # noqa: E402
import vector_db.indexer as indexer  # noqa: E402
from retrieval import Found, RetrievalError, SearchResult  # noqa: E402
from retrieval import fusion as fusion_module  # noqa: E402

VECTOR = [0.1] * 1024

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


class FakePoint:
    """Заглушка точки Qdrant: payload + score (как в ответе query_points)."""

    def __init__(self, payload, score=0.9):
        self.payload = payload
        self.score = score


def make_points(n: int = 3):
    """Точки с убывающими RRF-скорами — как в выдаче query_points после RRF."""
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
            score=round(0.0327 - 0.001 * i, 4),
        )
        for i in range(n)
    ]


@pytest.fixture
def embed_calls(monkeypatch):
    """Мок indexer.embed: записи вызовов + один вектор на каждый текст."""
    calls = []

    def fake_embed(texts):
        calls.append(list(texts))
        return [VECTOR for _ in texts]

    monkeypatch.setattr(indexer, "embed", fake_embed)
    return calls


@pytest.fixture
def hybrid_state(monkeypatch):
    """Мок indexer.search_hybrid: настраиваемые точки + записи вызовов."""
    state = {"points": make_points(), "calls": []}

    def fake_search_hybrid(dense_vector, query_text, dense_limit=50, bm25_limit=50):
        state["calls"].append(
            {
                "dense_vector": dense_vector,
                "query_text": query_text,
                "dense_limit": dense_limit,
                "bm25_limit": bm25_limit,
            }
        )
        return state["points"]

    monkeypatch.setattr(indexer, "search_hybrid", fake_search_hybrid)
    return state


@pytest.fixture
def fixed_hybrid_params(monkeypatch):
    """Фиксированные параметры hybrid: тесты не зависят от config.yaml."""
    monkeypatch.setattr(fusion_module, "hybrid_dense_limit", lambda: 50)
    monkeypatch.setattr(fusion_module, "hybrid_bm25_limit", lambda: 50)


# --- Сценарий 1: маппинг точек в Found -------------------------------------------


def test_hybrid_points_mapped_to_found_sorted_by_score(
    embed_calls, hybrid_state, fixed_hybrid_params
):
    """Точки search_hybrid -> Found в порядке убывания RRF-score."""
    # Реверс: хранилище вернуло вперемешку — сортировка в fuse восстанавливает.
    hybrid_state["points"] = list(reversed(make_points(3)))
    result = fusion_module.fuse("как настроить qdrant")

    assert isinstance(result, SearchResult)
    assert all(isinstance(f, Found) for f in result.found)
    assert [f.score for f in result.found] == sorted(
        (f.score for f in result.found), reverse=True
    )
    top = result.found[0]
    assert top.file == "01_obzor/doc0.md"
    assert top.text == "Содержимое чанка 0"
    assert top.header == "Заголовок 0"
    assert top.metadata["path"] == "01_obzor/doc0.md"


# --- Сценарий 2: запрос не переписывается ----------------------------------------


def test_queries_equals_original_query(embed_calls, hybrid_state, fixed_hybrid_params):
    """queries — ровно [query]: гибрид не переписывает запрос."""
    result = fusion_module.fuse("что такое RAG")
    assert result.queries == ["что такое RAG"]


# --- Сценарий 3: усечение до limit ------------------------------------------------


def test_results_truncated_to_limit(embed_calls, hybrid_state, fixed_hybrid_params):
    """search_hybrid вернул 10 точек -> fuse усекает до limit."""
    hybrid_state["points"] = make_points(10)
    assert len(fusion_module.fuse("в", limit=8).found) == 8
    assert len(fusion_module.fuse("в", limit=2).found) == 2


def test_default_limit_is_top_n_from_config(monkeypatch, tmp_path):
    """Дефолт limit fuse — hybrid_top_n() из config.yaml (top_n: 6)."""
    config = tmp_path / "config.yaml"
    config.write_text(VALID_CONFIG + "hybrid:\n  top_n: 6\n", encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()
    assert fusion_module.hybrid_top_n() == 6


# --- Сценарий 4: пустая выдача -----------------------------------------------------


def test_empty_hybrid_results_empty_found_with_query(
    embed_calls, hybrid_state, fixed_hybrid_params
):
    """Пустая выдача -> found=[], queries=[query] (отказ ТЗ, журнал ведётся)."""
    hybrid_state["points"] = []
    result = fusion_module.fuse("абракадабра")
    assert result.found == []
    assert result.queries == ["абракадабра"]


# --- Сценарий 5: embed с [query], вектор уходит в search_hybrid --------------------


def test_embed_called_with_single_query_and_vector_forwarded(
    embed_calls, hybrid_state, fixed_hybrid_params
):
    """indexer.embed вызывается с [query]; вектор уходит в search_hybrid."""
    fusion_module.fuse("вопрос про чанкер")
    assert embed_calls == [["вопрос про чанкер"]]
    assert hybrid_state["calls"][0]["dense_vector"] == VECTOR
    assert hybrid_state["calls"][0]["query_text"] == "вопрос про чанкер"


# --- Сценарий 6: search_hybrid -> query_points (prefetch/RRF/limit) -----------------


class FakeFusionClient:
    """Мок Qdrant-клиента: query_points с prefetch/RRF, записи вызовов."""

    def __init__(self, points):
        self.points = points
        self.calls = []

    def query_points(self, collection_name, prefetch, query, limit, **kwargs):
        self.calls.append(
            {
                "collection_name": collection_name,
                "prefetch": prefetch,
                "query": query,
                "limit": limit,
                "kwargs": kwargs,
            }
        )
        return SimpleNamespace(points=self.points[:limit])


def test_search_hybrid_uses_two_prefetches_and_rrf(monkeypatch):
    """search_hybrid: два Prefetch (dense без using, bm25 MatchText на content),
    query=FusionQuery(fusion=Fusion.RRF), limit=dense_limit+bm25_limit,
    using в вызове отсутствует."""
    from qdrant_client.models import FieldCondition
    from qdrant_client.models import MatchText as MT

    points = make_points(2)
    fake_client = FakeFusionClient(points)
    monkeypatch.setattr(indexer, "_get_client", lambda: fake_client)
    fake_settings = SimpleNamespace(qdrant=SimpleNamespace(collection="docs"))
    monkeypatch.setattr(indexer, "_get_settings", lambda: fake_settings)

    out = indexer.search_hybrid(
        VECTOR, "основал Квадратов", dense_limit=50, bm25_limit=50
    )

    assert out == points[:100]
    call = fake_client.calls[0]
    assert call["collection_name"] == "docs"
    assert call["limit"] == 100
    assert call["kwargs"] == {}  # using не передаётся (плоская схема векторов)

    dense_pf, bm25_pf = call["prefetch"]
    assert isinstance(dense_pf, Prefetch)
    assert dense_pf.query == VECTOR
    assert dense_pf.limit == 50
    assert dense_pf.using is None

    assert isinstance(bm25_pf, Prefetch)
    assert bm25_pf.limit == 50
    cond = bm25_pf.filter.must[0]
    assert isinstance(cond, FieldCondition)
    assert cond.key == "content"
    assert isinstance(cond.match, MT)
    assert cond.match.text == "основал Квадратов"

    assert isinstance(call["query"], FusionQuery)
    assert call["query"].fusion == Fusion.RRF


# --- Сценарий 7: ensure_payload_index идемпотентен ----------------------------------


class FakeIndexClient:
    """Мок клиента для ensure_payload_index: payload_schema + счётчик вызовов."""

    def __init__(self, payload_schema):
        self.payload_schema = payload_schema
        self.create_calls = []

    def get_collection(self, collection_name):
        return SimpleNamespace(payload_schema=self.payload_schema)

    def create_payload_index(self, collection_name, field_name, field_schema):
        self.create_calls.append(
            {
                "collection_name": collection_name,
                "field_name": field_name,
                "field_schema": field_schema,
            }
        )


def test_ensure_payload_index_creates_once(monkeypatch):
    """Нет индекса -> create_payload_index 1 раз (content / TEXT)."""
    client = FakeIndexClient({})
    monkeypatch.setattr(indexer, "_get_client", lambda: client)
    fake_settings = SimpleNamespace(qdrant=SimpleNamespace(collection="docs"))
    monkeypatch.setattr(indexer, "_get_settings", lambda: fake_settings)

    indexer.ensure_payload_index()

    assert len(client.create_calls) == 1
    assert client.create_calls[0]["collection_name"] == "docs"
    assert client.create_calls[0]["field_name"] == "content"
    assert client.create_calls[0]["field_schema"] == PayloadSchemaType.TEXT


def test_ensure_payload_index_idempotent_when_exists(monkeypatch):
    """Индекс уже есть (payload_schema == {"content": "text"}) -> вызовов нет."""
    client = FakeIndexClient({"content": "text"})
    monkeypatch.setattr(indexer, "_get_client", lambda: client)
    fake_settings = SimpleNamespace(qdrant=SimpleNamespace(collection="docs"))
    monkeypatch.setattr(indexer, "_get_settings", lambda: fake_settings)

    indexer.ensure_payload_index()

    assert client.create_calls == []


# --- Сценарий 8: ошибки --------------------------------------------------------------


def test_embedding_error_propagates_unchanged(hybrid_state, monkeypatch):
    """EmbeddingError из эмбеддинга не глотается (routes.py -> 502 Ollama)."""

    def boom(texts):
        raise indexer.EmbeddingError("Ollama недоступна после 3 попыток")

    monkeypatch.setattr(indexer, "embed", boom)
    with pytest.raises(indexer.EmbeddingError):
        fusion_module.fuse("вопрос")


def test_request_exception_from_embed_propagates(hybrid_state, monkeypatch):
    """RequestException из эмбеддинга пробрасывается (routes.py -> 502 Ollama)."""

    def boom(texts):
        raise requests_lib.exceptions.ConnectionError("mock ollama down")

    monkeypatch.setattr(indexer, "embed", boom)
    with pytest.raises(requests_lib.exceptions.RequestException):
        fusion_module.fuse("вопрос")


def test_search_hybrid_error_wrapped_in_retrieval_error(
    embed_calls, fixed_hybrid_params, monkeypatch
):
    """Любая ошибка search_hybrid -> RetrievalError (routes.py -> 502 Qdrant)."""

    def boom(dense_vector, query_text, dense_limit=50, bm25_limit=50):
        raise requests_lib.exceptions.ConnectionError("mock qdrant down")

    monkeypatch.setattr(indexer, "search_hybrid", boom)
    with pytest.raises(RetrievalError, match="Векторное хранилище недоступно"):
        fusion_module.fuse("вопрос")


def test_runtime_error_from_search_hybrid_wrapped(
    embed_calls, fixed_hybrid_params, monkeypatch
):
    """Непредвиденная ошибка хранилища тоже -> RetrievalError (502 Qdrant)."""

    def boom(dense_vector, query_text, dense_limit=50, bm25_limit=50):
        raise RuntimeError("mock qdrant bug")

    monkeypatch.setattr(indexer, "search_hybrid", boom)
    with pytest.raises(RetrievalError):
        fusion_module.fuse("вопрос")


# --- Сценарий 9: retrieval.search делегирует fusion.fuse (SEARCH_MODE=hybrid) ------


def test_retrieval_search_delegates_to_fuse(
    monkeypatch, tmp_path, embed_calls, hybrid_state, fixed_hybrid_params
):
    """retrieval.search — единая точка входа: при SEARCH_MODE=hybrid вызывает
    fusion.fuse, limit доходит."""
    config = tmp_path / "config.yaml"
    config.write_text(VALID_CONFIG, encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()
    monkeypatch.setenv("SEARCH_MODE", "hybrid")
    hybrid_state["points"] = make_points(5)
    result = retrieval_package.search("вопрос", limit=2)

    assert isinstance(result, SearchResult)
    assert result.queries == ["вопрос"]
    assert len(result.found) == 2
    assert hybrid_state["calls"][0]["dense_limit"] == 50
    assert hybrid_state["calls"][0]["bm25_limit"] == 50


def test_hybrid_params_invalid_raise_config_error(monkeypatch, tmp_path):
    """Некорректные значения секции hybrid (<= 0 / не int) -> ConfigError
    (fail-fast, ToDo-22), а не молчаливый дефолт: опечатка видна при старте."""
    config = tmp_path / "config.yaml"
    config.write_text(
        VALID_CONFIG + "hybrid:\n  dense_limit: -1\n  bm25_limit: 0\n  top_n: x\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()

    with pytest.raises(settings_module.ConfigError):
        fusion_module.hybrid_dense_limit()


def test_hybrid_params_defaults_when_section_missing(monkeypatch, tmp_path):
    """Секции hybrid нет в валидном конфиге -> дефолты 50/50/8 (Settings)."""
    config = tmp_path / "config.yaml"
    config.write_text(VALID_CONFIG, encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()

    assert fusion_module.hybrid_dense_limit() == fusion_module.DEFAULT_DENSE_LIMIT
    assert fusion_module.hybrid_bm25_limit() == fusion_module.DEFAULT_BM25_LIMIT
    assert fusion_module.hybrid_top_n() == fusion_module.DEFAULT_TOP_N


def test_hybrid_params_config_file_missing_raises_config_error(monkeypatch):
    """Файл конфига отсутствует -> ConfigError из load_settings (fail-fast):
    чтение параметров больше не глотает ошибку отсутствия конфига (ToDo-22)."""
    monkeypatch.setattr(settings_module, "CONFIG_PATH", "/nonexistent/config.yaml")
    settings_module.reset_settings_cache()

    with pytest.raises(settings_module.ConfigError):
        fusion_module.hybrid_dense_limit()
