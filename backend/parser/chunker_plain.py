"""Стратегия чанкования плоского текста (.txt).

Правила (ToDo-03):
- Секции отсекаются по строкам вида ``[Название]`` (весь строка — скобка);
  имя секции становится `header` чанка.
- Текст до первой секции — чанк-шапка с `header=""`.
- Нет секций — разбиение по абзацам (`_split_section` с `header=""`).
- Общие правила: чанк = {content, header, chunk_idx}; пустые чанки не
  возвращаются; `chunk_idx` сквозной с 0; лимит MAX_CHUNK_SIZE символов.

Функция чистая: без сети и файловой системы.
"""

import re
from typing import List

from .chunker import MAX_CHUNK_SIZE, Chunk, _split_section

# Строка-заголовок секции: только [Название] (скобка целиком, внутри — текст).
_SECTION_RE = re.compile(r"^\s*\[[^\]]+\]\s*$")


def chunk_txt(text: str) -> List[Chunk]:
    """Разбить плоский текст на чанки по секциям ``[Название]`` и абзацам."""
    chunks: List[Chunk] = []
    header = ""
    section: List[str] = []

    def flush_section() -> None:
        pieces = _split_section(header, section, MAX_CHUNK_SIZE)
        for piece in pieces:
            content = (header + "\n" + piece).strip()
            if not content:
                continue
            chunks.append(
                {"content": content, "header": header, "chunk_idx": len(chunks)}
            )

    for raw_line in text.split("\n"):
        line = raw_line.rstrip("\r")
        if _SECTION_RE.match(line):
            flush_section()
            section = []
            header = line.strip()
            continue
        section.append(line)

    flush_section()
    return chunks
