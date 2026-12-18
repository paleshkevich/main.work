"""RRF-фьюжн dense+sparse выдач: заглушка расширения (ToDo-09 -> ToDo-13).

Планируемая реализация (ToDo-13, эксперименты ТЗ по гибридному поиску):
несколько `SearchResult` (dense BGE-M3 + sparse BM25) сливаются в один
`SearchResult` по Reciprocal Rank Fusion: для каждого чанка
`score = sum(1 / (k + rank_i))` по всем выдачам, где он встретился
(стандартно k=60). `found` сортируется по итоговому score; `queries`
объединяются без дубликатов, сохраняя порядок. Контракт — как у dense:
ошибки пробрасываются, HTTP-коды ставит routes.py.

Маршруты API используют только `retrieval.search` (ToDo-09) — при включении
фьюжна правится только слой retrieval, без изменений routes.py и журнала.
"""


def fuse(dense_result, sparse_result, k: int = 60):
    """Слить dense- и sparse-выдачи в единый SearchResult по RRF (ToDo-13)."""
    raise NotImplementedError("RRF-фьюжн будет реализован в ToDo-13")
