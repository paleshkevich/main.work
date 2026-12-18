"""Стратегия чанкования CSV-таблиц (.csv).

Правила (ToDo-03):
- Комментарии-`#` до строки заголовков — в каждый чанк (контекст редакции
  защищает от устаревших значений в вопросах).
- Заголовочная строка колонок — в каждый чанк (строка данных без контекста
  колонок бессмысленна).
- Строки данных группируются в чанки по бюджету MAX_CHUNK_SIZE символов;
  группа разрезается при смене значения первого столбца (например, года),
  чтобы `ИТОГО`-строка не отрывалась от своего года.
- Парсинг через `csv.reader` стандартной библиотеки.
- Общие правила: чанк = {content, header, chunk_idx}; пустые чанки не
  возвращаются; `chunk_idx` сквозной с 0.

Функция чистая: без сети и файловой системы.
"""

import csv
from typing import List, Optional

from .chunker import MAX_CHUNK_SIZE, Chunk


# Строка-комментарий: начинается с `#` (после возможных пробелов).
def _is_comment(line: str) -> bool:
    return line.lstrip().startswith("#")


def _split_rows(rows: List[str], budget: int) -> List[List[str]]:
    """Разрезать строки данных на группы, не превышающие бюджет.

    Группа закрывается при смене значения первого столбца или при
    переполнении бюджета. Каждая непустая строка попадает хотя бы в одну
    группу; пустые строки игнорируются.
    """
    groups: List[List[str]] = []
    current: List[str] = []
    current_len = 0
    key: Optional[str] = None

    for row in rows:
        row = row.strip()
        if not row:
            continue
        cells = next(csv.reader([row]), [])
        row_key = cells[0] if cells else ""
        row_len = len(row) + (1 if current else 0)
        if current and (row_key != key or current_len + row_len > budget):
            groups.append(current)
            current, current_len = [], 0
            row_len = len(row)
        current.append(row)
        current_len += row_len
        key = row_key

    if current:
        groups.append(current)
    return groups


def chunk_csv(text: str) -> List[Chunk]:
    """Разбить CSV-таблицу на чанки: комментарии и колонки — в каждом чанке."""
    lines = text.split("\n")

    comments: List[str] = []
    header_row: Optional[str] = None
    data_lines: List[str] = []
    for raw_line in lines:
        line = raw_line.rstrip("\r")
        if header_row is None:
            stripped = line.strip()
            if not stripped:
                continue
            if _is_comment(line):
                comments.append(stripped)
                continue
            header_row = stripped
            continue
        data_lines.append(line)

    if header_row is None:
        # Заголовка нет: комментарии (если есть) — один чанк-шапка.
        if comments:
            content = "\n".join(comments)
            return [
                {"content": content, "header": "", "chunk_idx": 0}
            ]
        return []

    fixed_block = "\n".join(comments + [header_row])
    budget = MAX_CHUNK_SIZE - len(fixed_block) - 1
    if budget <= 0:
        budget = 1

    chunks: List[Chunk] = []
    for group in _split_rows(data_lines, budget):
        content = "\n".join([fixed_block] + group).strip()
        if not content:
            continue
        chunks.append(
            {"content": content, "header": "", "chunk_idx": len(chunks)}
        )
    return chunks
