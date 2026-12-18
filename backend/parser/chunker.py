"""Разбиение документов на чанки (Шаг 4: Парсер) — диспетчер форматов.

`chunk_file(path, text)` — чистая функция: без побочных эффектов, без обращений
к сети и файловой системе, одинаковый вход даёт одинаковый результат.
Сигнатура не меняется (вызывается из `indexer._upsert_chunks`).

Диспетчеризация по расширению `path` (ToDo-03):
- `.md`        — Markdown: секции по заголовкам `#`..`######`, абзацы;
- `.txt`       — плоский текст: секции по строкам `[Название]`, абзацы;
- `.csv`       — таблицы: комментарии-`#` и заголовок колонок в каждом чанке;
- `.json`      — структурированные данные: рекурсивно по узлам;
- `.yaml/.yml` — структурированные данные: рекурсивно по узлам
                 (ошибка парсинга — деградация до txt-стратегии).

Общие правила всех стратегий: чанк = {content, header, chunk_idx};
пустые чанки не возвращаются; `chunk_idx` сквозной с 0; лимит
MAX_CHUNK_SIZE символов (пересчёт в токены — ToDo-13).

Правила Markdown-стратегии:
- Секции отсекаются по заголовкам Markdown (`#`..`######`); строки с `#`
  внутри fenced-блоков (``` или ~~~) заголовками не считаются.
- `header` чанка — текст последнего заголовка, открывшего секцию; для текста
  до первого заголовка — `""` (преамбула).
- Секция длиннее `MAX_CHUNK_SIZE` делится по абзацам (двойной перевод строки);
  одиночные длинные абзацы — по предложениям.
"""

import os
import re
from typing import Dict, List

from .metadata import extract_metadata

# Лимит размера чанка в символах (с текстом заголовка — не больше MAX_CHUNK_SIZE).
MAX_CHUNK_SIZE = 2400

# Приближение ~4 символа на токен: 2400 символов ~ 600 токенов на чанк.

_FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")

Chunk = Dict[str, object]
"""Структура чанка: {content: str, header: str, chunk_idx: int}."""


def _fence_marker(line: str):
    """Маркер fenced-блока в строке или None.

    Открывающая строка может нести info-строку (```bash, ```python);
    закрывающая — только «голый» маркер без текста после него.
    """
    match = _FENCE_RE.match(line)
    if not match:
        return None
    if match.group(2) == line.strip():
        return match.group(2)  # закрывающий (или открывающий без info-строки)
    # Открывающий с info-строкой (```bash): маркер + непустой хвост.
    tail = line.strip()[len(match.group(2)) :].strip()
    return match.group(2) if tail else None


def _split_section(
    header: str, section_lines: List[str], max_size: int
) -> List[str]:
    """Разделить тело одной секции на куски, не превышающие max_size.

    Деление сначала по абзацам (пустая строка = граница абзаца), затем
    переполненные абзацы делятся по предложениям. Заголовок входит
    в каждый кусок и учитывается в лимите.
    """
    budget = max_size - len(header) - 1
    if budget <= 0:
        budget = 1

    paragraphs: List[List[str]] = []
    current: List[str] = []
    for line in section_lines:
        if line.strip() == "":
            if current:
                paragraphs.append(current)
                current = []
        else:
            current.append(line)
    if current:
        paragraphs.append(current)

    pieces: List[str] = []
    buf: List[str] = []
    buf_len = 0
    for para in paragraphs:
        para_text = "\n".join(para)
        if len(para_text) > budget:
            if buf:
                pieces.append("\n".join(buf))
                buf, buf_len = [], 0
            for sentence in _SENTENCE_SPLIT_RE.split(para_text):
                if buf_len + len(sentence) + (1 if buf else 0) > budget and buf:
                    pieces.append("\n".join(buf))
                    buf, buf_len = [], 0
                buf.append(sentence)
                buf_len += len(sentence) + (1 if buf_len else 0)
            continue
        add_len = len(para_text) + (1 if buf else 0)
        if buf_len + add_len > budget:
            pieces.append("\n".join(buf))
            buf, buf_len = [], 0
            add_len = len(para_text)
        buf.append(para_text)
        buf_len += add_len
    if buf:
        pieces.append("\n".join(buf))
    return pieces


def _chunk_md(text: str) -> List[Chunk]:
    """Разбить текст Markdown-документа на чанки по заголовкам и абзацам."""
    chunks: List[Chunk] = []
    header = ""
    section: List[str] = []
    in_fence = False
    fence_marker = ""

    def flush_section() -> None:
        pieces = _split_section(header, section, MAX_CHUNK_SIZE)
        for piece in pieces:
            content = (header + "\n" + piece).strip()
            if not content:
                continue
            chunks.append({"content": content, "header": header, "chunk_idx": len(chunks)})

    for raw_line in text.split("\n"):
        line = raw_line.rstrip("\r")
        marker = _fence_marker(line)
        if marker is not None:
            if not in_fence:
                in_fence, fence_marker = True, marker
            elif marker == fence_marker:
                in_fence = False
        if not in_fence:
            meta = extract_metadata(line)
            if meta["level"] > 0:
                flush_section()
                section = []
                # Текст заголовка берём из extract_metadata (единый
                # источник правил заголовков для чанкера и индексатора).
                header = str(meta["header"])
                continue
        section.append(line)

    flush_section()
    return chunks


def chunk_file(path: str, text: str) -> List[Chunk]:
    """Разбить текст документа на чанки; стратегия — по расширению пути.

    Аргумент path используется как контекст вызова (выбор стратегии по
    расширению; metadata.path индексатора строится из него снаружи);
    разбиение зависит только от text.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        from .chunker_plain import chunk_txt

        return chunk_txt(text)
    if ext == ".csv":
        from .chunker_csv import chunk_csv

        return chunk_csv(text)
    if ext == ".json":
        from .chunker_structured import chunk_json

        return chunk_json(text)
    if ext in (".yaml", ".yml"):
        from .chunker_structured import chunk_yaml

        return chunk_yaml(text)
    # .md и всё остальное (по умолчанию) — текущая md-логика.
    return _chunk_md(text)
