"""Cross-encoder реранк поверх кандидатов: заглушка (ToDo-09 -> ToDo-13).

Планируемая реализация (ToDo-13, эксперименты ТЗ по качеству поиска):
на вход — SearchResult с кандидатами (top-k после dense/fusion), cross-encoder
(например, BGE-reranker через Ollama/локальный инференс) пересчитывает
релевантность пары (запрос, чанк) и возвращает новый SearchResult:
`found` — переупорядоченные кандидаты (усечённые до top_n) с итоговыми
скорами реранкера, `queries` — без изменений. Ошибки инференса
пробрасываются как есть — HTTP-коды ставит routes.py.

Маршруты API используют только `retrieval.search` (ToDo-09) — при включении
реранка правится только слой retrieval.
"""


def rerank(query: str, candidates, top_n: int = 5):
    """Пересчитать релевантность кандидатов cross-encoder'ом (ToDo-13)."""
    raise NotImplementedError("Cross-encoder реранк будет реализован в ToDo-13")
