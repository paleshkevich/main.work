"""Dense-поиск: первая реализация слоя retrieval (ToDo-09).

Перенос прежней логики `routes._search_chunks` без изменения поведения
(dense top-k, как сейчас): эмбеддинг запроса через публичный
`indexer.embed([query])` (Ollama, модель из config.yaml — ADR-011) -> поиск
top-k через публичный `indexer.search(vector, limit)` (Qdrant query_points)
-> маппинг точек в `Found`. Это базовый вариант для экспериментов ТЗ:
альтернативные реализации (fusion/rerank/rewrite — ToDo-13) подключаются
как отдельные модули того же контракта, без правок routes.py.

Ошибки не глотаются: ошибки эмбеддинга (`EmbeddingError`,
`requests.RequestException`) пробрасываются как есть, ошибки векторного
хранилища оборачиваются в `RetrievalError` — HTTP 502 ставит routes.py,
слой retrieval не зависит от FastAPI.
"""

from typing import List

import requests as requests_lib
from qdrant_client.models import ScoredPoint
from vector_db import indexer

from . import Found, RetrievalError, SearchResult


def search(query: str, limit: int = 8) -> SearchResult:
    """Dense top-k: точки Qdrant -> Found в порядке убывания score.

    Эксперимент ToDo-13/02 (вариант topk): лимит по умолчанию 8 чанков
    в промпт (было 5); в маршрутах /ask дефолт согласован (_ask_core).
    Поиск выполняется по `queries[0]` — фактическому поисковому запросу:
    вариант rewrite (ToDo-13/03) передаёт сюда уже переписанный запрос,
    и он же попадает в журнал (SearchResult.queries). Ошибки эмбеддинга
    пробрасываются как есть (502 Ollama в routes.py), ошибки поиска ->
    RetrievalError (502 Qdrant в routes.py).
    """
    queries = [query]
    try:
        vectors = indexer.embed([queries[0]])
    except (indexer.EmbeddingError, requests_lib.exceptions.RequestException):
        raise
    try:
        points: List[ScoredPoint] = indexer.search(vectors[0], limit=limit)
    except Exception as exc:
        raise RetrievalError(f"Векторное хранилище недоступно: {exc}") from exc
    found = [_map_point(point) for point in points]
    found.sort(key=lambda f: f.score, reverse=True)
    return SearchResult(found=found, queries=queries)


def _map_point(point: ScoredPoint) -> Found:
    """Точка Qdrant -> Found (payload-схема ADR-002: content + metadata)."""
    payload = point.payload if isinstance(point.payload, dict) else {}
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    return Found(
        file=str(metadata.get("path", "")),
        text=str(payload.get("content", "")),
        score=float(point.score) if point.score is not None else 0.0,
        header=str(metadata.get("header", "")),
        metadata=metadata,
    )
