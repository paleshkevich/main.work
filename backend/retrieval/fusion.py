"""Вариант hybrid: dense (BGE-M3) + BM25 (Qdrant TEXT index) + RRF (ToDo-13/05).

Слияние выполняет сам Qdrant серверным RRF (`query=FusionQuery(fusion=
Fusion.RRF)`, k=60 — серверный дефолт): indexer.search_hybrid отправляет
два prefetch (dense-вектор + BM25-матч по `content`) и получает единый
ранжированный список точек с RRF-score. Здесь — эмбеддинг запроса, вызов
`search_hybrid`, маппинг точек в `Found` и усечение до `limit`.

Параметры читаются из секции `hybrid` config.yaml (сырой `load_config()`,
как в crag.py); при ошибке/отсутствии секции — дефолты. Гибрид не
переписывает запрос: `queries = [query]`. Контракт — как у dense: ошибки
эмбеддинга пробрасываются как есть (-> 502 Ollama в routes.py), ошибки
хранилища оборачиваются в `RetrievalError` (-> 502 Qdrant).

Маршруты API используют только `retrieval.search` (ToDo-09) — при включении
гибрида правится только слой retrieval, без изменений routes.py и журнала.
"""

from typing import List

import requests as requests_lib
from settings import load_config
from vector_db import indexer

from . import RetrievalError, SearchResult
from .dense import _map_point

# Дефолты, если секция hybrid в config.yaml отсутствует или некорректна
# (гибрид — эксперимент, падать из-за него нельзя, как и rewrite/crag).
DEFAULT_DENSE_LIMIT = 50
DEFAULT_BM25_LIMIT = 50
DEFAULT_TOP_N = 8


def hybrid_dense_limit() -> int:
    """Кандидатов из dense-выдачи: config.yaml `hybrid.dense_limit`.

    Сырой dict из load_config(): секция Settings для hybrid не заводилась
    (ToDo-13/05 правит только слой retrieval). Некорректное значение
    (не int / <= 0) — дефолт DEFAULT_DENSE_LIMIT.
    """
    try:
        node = load_config().get("hybrid")
        value = int(node.get("dense_limit")) if isinstance(node, dict) else None
        return value if value and value > 0 else DEFAULT_DENSE_LIMIT
    except Exception:
        return DEFAULT_DENSE_LIMIT


def hybrid_bm25_limit() -> int:
    """Кандидатов из BM25-выдачи: config.yaml `hybrid.bm25_limit`.

    Аналогично hybrid_dense_limit(): некорректное значение — дефолт
    DEFAULT_BM25_LIMIT.
    """
    try:
        node = load_config().get("hybrid")
        value = int(node.get("bm25_limit")) if isinstance(node, dict) else None
        return value if value and value > 0 else DEFAULT_BM25_LIMIT
    except Exception:
        return DEFAULT_BM25_LIMIT


def hybrid_top_n() -> int:
    """Сколько чанков идёт в промпт после fusion: config.yaml `hybrid.top_n`.

    Аналогично crag_top_k(): некорректное значение — дефолт DEFAULT_TOP_N.
    RRF k=60 не конфигурируется: qdrant-client 1.12.1 поле `k` не передаёт,
    сервер Qdrant использует стандартный k=60.
    """
    try:
        node = load_config().get("hybrid")
        value = int(node.get("top_n")) if isinstance(node, dict) else None
        return value if value and value > 0 else DEFAULT_TOP_N
    except Exception:
        return DEFAULT_TOP_N


def fuse(query: str, limit: int = 8) -> SearchResult:
    """Гибридный dense+BM25 поиск с серверным RRF-слиянием (ToDo-13/05).

    Эмбеддинг запроса через `indexer.embed([query])` (Ollama, модель из
    config.yaml — ADR-011) -> гибридный поиск `indexer.search_hybrid`
    (Qdrant: dense prefetch + BM25 prefetch, слияние RRF) -> маппинг точек
    в `Found` -> сортировка по RRF-score и усечение до `limit`. queries =
    [query] — гибрид запрос не переписывает. Ошибки эмбеддинга
    (`EmbeddingError`, `requests.RequestException`) пробрасываются как есть,
    ошибки хранилища -> RetrievalError (HTTP 502 ставит routes.py).
    """
    queries = [query]
    try:
        vectors = indexer.embed([queries[0]])
    except (indexer.EmbeddingError, requests_lib.exceptions.RequestException):
        raise
    try:
        points: List = indexer.search_hybrid(
            vectors[0],
            queries[0],
            dense_limit=hybrid_dense_limit(),
            bm25_limit=hybrid_bm25_limit(),
        )
    except Exception as exc:
        raise RetrievalError(f"Векторное хранилище недоступно: {exc}") from exc
    found = [_map_point(point) for point in points]
    found.sort(key=lambda f: f.score, reverse=True)
    return SearchResult(found=found[:limit], queries=queries)
