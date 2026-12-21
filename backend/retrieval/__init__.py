"""Слой retrieval: единая точка поиска (ToDo-09).

Каждый вариант поиска — реализация одного интерфейса `search(query, limit) ->
SearchResult` в отдельном модуле пакета; маршруты API и журнал запросов
при смене варианта поиска не правятся (ToDo-13: BM25, BGE-M3 dense+sparse,
RRF-фьюжн `fusion`, реранкер `rerank`, query rewriting `rewrite`).

Вариант поиска переключается env `SEARCH_MODE` (ADR-015): `crag` (дефолт) |
`dense` | `hybrid`. Для `dense`/`hybrid` активен rewrite длинных запросов
(ToDo-13/03): длинный запрос (порог `rewrite.threshold_chars` в config.yaml,
дефолт 2000 символов) сжимается LLM-вызовом в краткий поисковый запрос — он
уходит в поиск и в журнал (`SearchResult.queries`), исходный текст остаётся
вопросом для генерации. `crag` внешний rewrite не применяет.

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


def _maybe_rewrite(query: str) -> str:
    """Rewrite для dense/hybrid (ToDo-13/03): длинный запрос -> краткий поисковый.

    При `len(query) > rewrite.threshold_chars` (config.yaml, дефолт 2000)
    запрос сжимается LLM-вызовом `extract_query`; короткие идут как есть.
    Ошибки извлечения пробрасываются как есть (RequestException -> 502
    Ollama в routes.py).
    """
    from .rewrite import extract_query, threshold_chars

    if len(query) > threshold_chars():
        from .condense import condense_question
        from .rewrite import question_max_chars

        # ToDo-23 (ADR-017): сжать вход до бюджета LLM (формат-агностично).
        return extract_query(condense_question(query, question_max_chars()))
    return query


def search(query: str, limit: int = 5) -> SearchResult:
    """Единая точка поиска: диспетчер по env `SEARCH_MODE` (ADR-015).

    Режимы (нормализация strip().lower(), дефолт при незаданном/пустом env —
    `crag`; неизвестное значение — `ConfigError` из `settings.search_mode`):

    - `crag` (дефолт) — двухраундовый dense по порогу уверенности top-1
      (`crag.search`); **внешний rewrite не применяется** — внутри crag своя
      логика расширения/сжатия запроса во 2-м раунде;
    - `dense` — rewrite длинных запросов (`_maybe_rewrite`) + dense top-8
      (`dense.search`);
    - `hybrid` — rewrite длинных запросов + dense+BM25 с RRF-фьюжном
      (`fusion.fuse`).

    Контракт SearchResult одинаков для всех режимов: `found` — по убыванию
    релевантности, `queries` — фактически ушедшие в поиск запросы (журнал
    queries.jsonl). Ошибки пробрасываются как есть (routes.py -> 502).
    """
    from settings import search_mode

    mode = search_mode()
    if mode == "hybrid":
        from .fusion import fuse

        return fuse(_maybe_rewrite(query), limit)
    if mode == "dense":
        from .dense import search as dense_search

        return dense_search(_maybe_rewrite(query), limit)
    # crag — режим по умолчанию (своя логика rewrite/expansion внутри)
    from .crag import search as crag_search

    return crag_search(query, limit)


__all__ = ["Found", "RetrievalError", "SearchResult", "search"]
