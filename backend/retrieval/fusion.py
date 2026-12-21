"""Вариант hybrid: dense (BGE-M3) + BM25 (Qdrant TEXT index) + RRF (ToDo-13/05).

Слияние выполняет сам Qdrant серверным RRF (`query=FusionQuery(fusion=
Fusion.RRF)`, k=60 — серверный дефолт): indexer.search_hybrid отправляет
два prefetch (dense-вектор + BM25-матч по `content`) и получает единый
ранжированный список точек с RRF-score. Здесь — эмбеддинг запроса, вызов
`search_hybrid`, маппинг точек в `Found` и усечение до `limit`.

Параметры читаются из секции `hybrid` config.yaml через `Settings`
(ToDo-22: парсинг в `_build_settings()`, кэш `load_settings()`);
отсутствие секции — дефолты, некорректное значение — ConfigError
(fail-fast). Гибрид не переписывает запрос: `queries = [query]`.
Контракт — как у dense: ошибки
эмбеддинга пробрасываются как есть (-> 502 Ollama в routes.py), ошибки
хранилища оборачиваются в `RetrievalError` (-> 502 Qdrant).

Маршруты API используют только `retrieval.search` (ToDo-09) — при включении
гибрида правится только слой retrieval, без изменений routes.py и журнала.
"""

from typing import List

import requests as requests_lib
from settings import (
    DEFAULT_BM25_LIMIT,  # noqa: F401  # переэкспорт для тестов (ToDo-22)
    DEFAULT_DENSE_LIMIT,  # noqa: F401  # переэкспорт для тестов (ToDo-22)
    DEFAULT_TOP_N,  # noqa: F401  # переэкспорт для тестов (ToDo-22)
    load_settings,
)
from vector_db import indexer

from . import RetrievalError, SearchResult
from .dense import _map_point

# Дефолты импортируются из settings.py (ToDo-22): единственное место хранения.
# Секция hybrid в config.yaml опциональна (отсутствие -> дефолты); некорректное
# значение -> ConfigError из Settings (fail-fast при старте, ToDo-22).


def hybrid_dense_limit() -> int:
    """Кандидатов из dense-выдачи: config.yaml `hybrid.dense_limit` (Settings)."""
    return load_settings().hybrid.dense_limit


def hybrid_bm25_limit() -> int:
    """Кандидатов из BM25-выдачи: config.yaml `hybrid.bm25_limit` (Settings)."""
    return load_settings().hybrid.bm25_limit


def hybrid_top_n() -> int:
    """Сколько чанков идёт в промпт после fusion: `hybrid.top_n` (Settings).

    RRF k=60 не конфигурируется: qdrant-client 1.12.1 поле `k` не передаёт,
    сервер Qdrant использует стандартный k=60.
    """
    return load_settings().hybrid.top_n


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
