"""Тесты чанкера backend/parser/chunker.py (Шаг 4: Парсер).

Запуск из корня репозитория: python -m pytest backend/tests/parser -v
"""
import os
import sys

BACKEND_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from parser.chunker import MAX_CHUNK_SIZE, chunk_file  # noqa: E402
from parser.metadata import extract_metadata  # noqa: E402

DOC = """# Заголовок первого уровня

Вводный абзац документа.

## Подзаголовок

Текст секции.

### Вложенный заголовок

Ещё текст.
"""


def test_chunk_file_is_pure():
    """Одинаковый вход — одинаковый результат (чистая функция)."""
    a = chunk_file("/data/md/a.md", DOC)
    b = chunk_file("/data/md/a.md", DOC)
    assert a == b


def test_fenced_hash_line_is_not_heading():
    """Строка `# не заголовок` внутри ```-блока не создаёт новую секцию."""
    text = (
        "## Реальная секция\n"
        "\n"
        "```bash\n"
        "# это комментарий, не заголовок\n"
        "echo hi\n"
        "```\n"
    )
    chunks = chunk_file("x.md", text)
    headers = [c["header"] for c in chunks]
    assert headers == ["Реальная секция"]
    assert "# это комментарий, не заголовок" in chunks[0]["content"]


def test_no_empty_chunks():
    """Пустые и whitespace-чанки не возвращаются."""
    text = "## A\n\n\n   \n\n## B\n\n\n\t\n\n"
    assert chunk_file("x.md", text) == []

    text_mixed = "## A\n\nСодержимое.\n\n## B\n\n\n\t\n\n"
    chunks = chunk_file("x.md", text_mixed)
    assert [c["header"] for c in chunks] == ["A"]
    assert all(c["content"].strip() for c in chunks)


def test_chunk_size_limit_and_paragraph_split():
    """Длинная секция делится по абзацам; лимит не превышен; chunk_idx с 0."""
    para = "Абзац текста. " * 30 + "\n\n"  # ~450 символов на абзац
    text = "## Длинная секция\n\n" + para * 12  # ~5400 символов
    chunks = chunk_file("x.md", text)
    assert len(chunks) > 1
    for i, c in enumerate(chunks):
        assert c["chunk_idx"] == i
        assert len(c["content"]) <= MAX_CHUNK_SIZE
    assert all(c["header"] == "Длинная секция" for c in chunks)


def test_file_without_headers():
    """Файл без заголовков — один чанк с пустым header, без исключений."""
    chunks = chunk_file("x.md", "Просто текст.\n\nВторой абзац.\n")
    assert len(chunks) >= 1
    assert all(c["header"] == "" for c in chunks)


def test_empty_file():
    """Пустой файл — пустой список чанков, без исключений."""
    assert chunk_file("x.md", "") == []
    assert chunk_file("x.md", "\n\n   \n") == []


def test_import_chunker_and_extract_metadata_exists():
    """`import chunker` проходит, `extract_metadata` существует и работает."""
    import parser.chunker as chunker_module

    assert callable(chunker_module.chunk_file)
    meta = extract_metadata("## Введение")
    assert meta["header"] == "Введение"
    assert meta["level"] == 2
