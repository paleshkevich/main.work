"""Слой retrieval: единая точка поиска (ToDo-09).

Каждый вариант поиска — реализация одного интерфейса `search(query, limit) ->
SearchResult` в отдельном модуле пакета; маршруты API и журнал запросов
при смене варианта поиска не правятся (ToDo-13: BM25, BGE-M3 dense+sparse,
RRF-фьюжн `fusion`, реранкер `rerank`, query rewriting `rewrite`).

Вариант rewrite (ToDo-13/03) активен в `search`: длинный запрос (порог
`rewrite.threshold_chars` в config.yaml, дефолт 2000 символов) сжимается
LLM-вызовом в краткий поисковый запрос — он уходит в dense-поиск и в журнал
(`SearchResult.queries`), исходный текст остаётся вопросом для генерации.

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
  -> 502 «Qdrant недоступен»;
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
    """Единая точка поиска: делегирует активной реализации (сейчас dense).

    Вариант rewrite (ToDo-13/03): длинный запрос (больше `rewrite.threshold_chars`
    в config.yaml, дефолт 2000 символов) сжимается LLM-вызовом `extract_query`
    в краткий поисковый запрос — в dense уходит он (`queries[0]`), исходный
    текст остаётся в вопросе для генерации ответа (routes.py); журнал
    queries.jsonl получает фактически ушедший в поиск запрос. Короткие запросы
    идут без rewriting: `queries = [query]`. Ошибки извлечения пробрасываются
    как есть (RequestException -> 502 Ollama в routes.py).

    Варианты поиска (гибрид+RRF, реранк — ToDo-13) подменяются здесь, без
    правок маршрутов и журнала. Ленивый импорт dense: пакет можно расширять,
    не трогая вызывающие модули.
    """
    from .dense import search as _dense_search
    from .rewrite import extract_query, threshold_chars

    search_query = query
    if len(query) > threshold_chars():
        search_query = extract_query(query)
    return _dense_search(search_query, limit)


__all__ = ["Found", "RetrievalError", "SearchResult", "search"]
