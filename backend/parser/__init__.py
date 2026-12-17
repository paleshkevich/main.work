"""Пакет парсера: чанкование документов и извлечение метаданных.

`chunker.chunk_file` — единая точка входа (диспетчер по расширению файла):
- `.md` — Markdown (`chunker._chunk_md`);
- `.txt` — плоский текст (`chunker_plain.chunk_txt`);
- `.csv` — CSV-таблицы (`chunker_csv.chunk_csv`);
- `.json` — JSON (`chunker_structured.chunk_json`);
- `.yaml/.yml` — YAML (`chunker_structured.chunk_yaml`).

Индексатор (`vector_db/indexer.py`) использует только `chunk_file`.
"""

from .chunker import MAX_CHUNK_SIZE, Chunk, chunk_file
from .chunker_csv import chunk_csv
from .chunker_plain import chunk_txt
from .chunker_structured import chunk_json, chunk_yaml
from .metadata import extract_metadata

__all__ = [
    "MAX_CHUNK_SIZE",
    "Chunk",
    "chunk_file",
    "chunk_txt",
    "chunk_csv",
    "chunk_json",
    "chunk_yaml",
    "extract_metadata",
]
