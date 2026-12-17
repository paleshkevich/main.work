"""Извлечение метаданных из заголовка Markdown-секции (Шаг 4: Парсер).

Используется `parser/chunker.py` и индексатором (`vector_db/indexer.py`)
для формирования payload Qdrant: `metadata {path, header, chunk_idx, file_hash}`.
Функция чистая: не обращается к сети и файловой системе.
"""

import re

# Уровень заголовка: от одной до шести `#` перед текстом.
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def extract_metadata(line: str) -> dict:
    """Извлечь метаданные из строки заголовка Markdown.

    Возвращает словарь с ключами:
    - ``level``: int — уровень заголовка (1..6); 0, если строка не заголовок;
    - ``header``: str — текст заголовка без решёток; "" для не-заголовка.

    Пример: ``extract_metadata("## Введение")`` ->
    ``{"level": 2, "header": "Введение"}``.
    """
    match = _HEADING_RE.match(line or "")
    if not match:
        return {"level": 0, "header": ""}
    return {"level": len(match.group(1)), "header": match.group(2).strip()}
