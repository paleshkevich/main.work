"""Слой retrieval: единая точка поиска (ToDo-09).

Каждый вариант поиска — реализация одного интерфейса `search(query, limit) ->
SearchResult` в отдельном модуле пакета; маршруты API и журнал запросов
при смене варианта поиска не правятся (ToDo-13: BM25, BGE-M3 dense+sparse,
RRF-фьюжн `fusion`, реранкер `rerank`, query rewriting `rewrite`).

Активный вариант — rerank (ToDo-13/06): dense-поиск top-50 кандидатов
(`rerank.top_k_retrieve`, bge-m3 1024d) -> cross-encoder `bge-reranker-v2-m3`
(ONNX Runtime в backend) переупорядочивает пары `(query, chunk)` по парной
релевантности -> top-K (`rerank.top_n`, дефолт 8) в промпт. В отличие от
crag (ToDo-13/07) запрос не переписывается: `SearchResult.queries` — ровно
`[query]`, журнал получает исходный вопрос.

Контракт SearchResult (проверяется тестами backend/tests/retrieval):
- `found` — список Found в порядке убывания итоговой релевантности (после
  фьюжна/реранка, если они есть; для dense — порядок score от Qdrant);
- `queries` — фактически использованные поисковые запросы: попадают в журнал
  logs/queries.jsonl (ToDo-07); без rewriting это [query];
- `Found.file` — rel-путь от docs/ (metadata.path точки Qdrant);
  `Found.text` — content чанка; `Found.score` — итоговый скор;
  `Found.header`/`Found.metadata` — заголовок секции и metadata чанка.

Ошибки пробрасываются в routes.py, который транслирует их в HTTP-коды:
- ошибки эмбеддинга (`indexer.EmbeddingError`, `requests.RequestException`)
  идут как есть -> 502 «Ollama недоступен»;
- ошибки этапа поиска в векторном хранилище оборачиваются в `RetrievalError`
  -> 502 «Qdrant недоступен» (включая ошибки загрузки/инференса реранкера);
- непредвиденные исключения не глотаются -> глобальный обработчик отдаёт 500.
"""

from dataclasses import dataclass
from typing import List


@dataclass
class Found:
    """Один найденный чанк: payload точки Qdrant в терминах журнала ТЗ."""

    file: str  # rel-путь от docs/ (metadata.path)
    text: str  # content чанка
    score: float  # итоговый скор (после фьюжна/реранка, если есть)
    header: str
    metadata: dict


@dataclass
class SearchResult:
    """Итог поиска: чанки по релевантности + реально использованные запросы.

    `queries` — то, что реально ушло в поиск (журнал queries.jsonl, ToDo-07);
    без rewriting совпадает с исходным вопросом: [query].
    """

    found: List[Found]  # в порядке убывания итоговой релевантности
    queries: List[str]  # фактически использованные поисковые запросы


class RetrievalError(Exception):
    """Ошибка векторного хранилища на этапе поиска (API мапит в 502 Qdrant)."""


def search(query: str, limit: int = 5) -> SearchResult:
    """Единая точка поиска: dense top-50 -> cross-encoder реранк -> top-K.

    Вариант rerank (ToDo-13/06): dense-поиск (`dense.search`) извлекает
    `rerank.top_k_retrieve` (дефолт 50) кандидатов, затем cross-encoder
    (`rerank.rerank`) переупорядочивает их по парной релевантности
    `(query, chunk)` и усекает до `limit` (дефолт маршрутов 8 согласован
    с `rerank.top_n`). Запрос не переписывается: `queries = [query]`,
    журнал queries.jsonl получает исходный вопрос. `found` — итоговый
    порядок после реранка, `score` — скор реранкера. Ошибки эмбеддинга
    пробрасываются как есть (502 Ollama в routes.py), ошибки поиска и
    реранкера -> RetrievalError (502 Qdrant в routes.py).

    `search` остаётся синхронной (контракт SearchResult, тесты без async):
    блокирующий ONNX-инференс выносится из event loop обёрткой
    `asyncio.to_thread` в routes.py. Ленивый импорт dense/rerank: пакет
    можно расширять, не трогая вызывающие модули.
    """
    from .dense import search as _dense_search
    from .rerank import rerank, top_k_retrieve

    candidates = _dense_search(query, limit=top_k_retrieve())
    return rerank(query, candidates.found, top_n=limit)


__all__ = ["Found", "RetrievalError", "SearchResult", "search"]
