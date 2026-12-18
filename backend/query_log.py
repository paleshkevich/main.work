"""Журнал запросов logs/queries.jsonl (ТЗ, ToDo-07).

На каждый отвечённый вопрос в журнал дописывается одна JSON-строка схемы ТЗ:
{"question": "...", "queries": ["..."],
 "found": [{"file": "...", "text": "...", "score": 0.82}], "answer": "..."}

Журнал читают eval/run.py (read_found) и eval/scoring.search_score — это наш
контракт к команде проверки: found — список в итоговом порядке (лучшие
первыми), chunk["file"] — путь относительно docs/, chunk["score"] — число.

Журнал — телеметрия: любая ошибка записи (диск/права) уходит в stderr и не
влияет на HTTP-ответ. Путь файла — из настроек: logs.path в config.yaml
(в контейнере /app/logs/queries.jsonl; дефолт — относительный
logs/queries.jsonl). Директория создаётся при первом обращении. queries —
«что искали на самом деле»: пока (без rewriting) это [question].
"""

import json
import os
import sys
import threading
from typing import Any, Dict, List

from settings import load_settings

# Один журнал на все потоки-запросы: append защищён локом, чтобы строки
# не перемешивались при параллельных /ask и /api/ask.
_lock = threading.Lock()

_LOG_PREFIX = "[query_log]"


def _log_path() -> str:
    """Путь журнала из настроек (logs.path в config.yaml)."""
    return load_settings().logs.path


def log_query(
    question: str, queries: List[str], found: List[Dict[str, Any]], answer: str
) -> None:
    """Дописать одну запись в журнал; ни при какой ошибке не бросает исключений.

    Формат JSONL: append одной строки (ensure_ascii=False) + '\\n',
    открытие-запись-закрытие на каждый вызов. Директория создаётся при первом
    обращении. Ошибка записи (диск/права) — сообщение в stderr, HTTP-ответ
    не затрагивается.
    """
    entry = {
        "question": question,
        "queries": queries,
        "found": found,
        "answer": answer,
    }
    try:
        path = _log_path()
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with _lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line)
    except Exception as exc:  # журнал не должен ронять ответ пользователю
        print(
            f"{_LOG_PREFIX} не удалось записать журнал запросов: {exc}",
            file=sys.stderr,
        )
