"""Тесты журнала запросов backend/query_log.py (ToDo-07).

Запуск из корня репозитория: python -m pytest backend/tests/test_query_log.py -v

Журнал — телеметрия ТЗ: одна JSON-строка на вопрос (append, JSONL), схема
{"question", "queries", "found", "answer"}; директория создаётся при первом
обращении; ошибка записи (диск/права) не бросает — сообщение в stderr.
Путь журнала подменяется через monkeypatch настроек (logs.path -> tmp_path).
"""

import json
import os
import sys
import threading
from types import SimpleNamespace

import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import query_log as query_log_module  # noqa: E402

FOUND = [
    {
        "file": "03_istoriya/istoriya_instituta.md",
        "text": "Институт основан в 1889 году",
        "score": 0.82,
    },
    {"file": "01_obchie/polozhenie.md", "text": "Общие положения", "score": 0.71},
]


def _patch_log_path(monkeypatch, path) -> None:
    """Подмена настроек: logs.path -> заданный путь (без чтения config.yaml)."""
    monkeypatch.setattr(
        query_log_module,
        "load_settings",
        lambda: SimpleNamespace(logs=SimpleNamespace(path=str(path))),
    )


@pytest.fixture
def log_path(tmp_path, monkeypatch):
    """Путь журнала в tmp_path (каталог logs/ ещё не существует)."""
    path = tmp_path / "logs" / "queries.jsonl"
    _patch_log_path(monkeypatch, path)
    return path


def _read_entries(log_path):
    lines = log_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


# --- Схема записи -----------------------------------------------------------------


def test_log_query_writes_jsonl_schema(log_path):
    """Одна запись -> одна строка с полями question/queries/found/answer."""
    query_log_module.log_query("Вопрос?", ["Вопрос?"], FOUND, "Ответ")

    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert set(entry.keys()) == {"question", "queries", "found", "answer"}
    assert entry["question"] == "Вопрос?"
    assert entry["queries"] == ["Вопрос?"]
    assert entry["found"] == FOUND
    assert entry["answer"] == "Ответ"


def test_log_query_ensure_ascii_false(log_path):
    """Русский текст пишется как есть (ensure_ascii=False), не \\u-последовательностями."""
    query_log_module.log_query(
        "Кто основал институт?", ["Кто основал институт?"], [], "Институт, 1889"
    )
    text = log_path.read_text(encoding="utf-8")
    assert "Кто основал институт?" in text
    assert "Институт, 1889" in text
    assert "\\u" not in text


def test_log_query_multiple_entries_one_line_each(log_path):
    """Несколько записей -> по одной строке на вызов, порядок сохраняется."""
    for i in range(3):
        query_log_module.log_query(
            f"вопрос {i}", [f"вопрос {i}"], FOUND[:1], f"ответ {i}"
        )

    entries = _read_entries(log_path)
    assert len(entries) == 3
    assert [e["question"] for e in entries] == ["вопрос 0", "вопрос 1", "вопрос 2"]
    assert [e["answer"] for e in entries] == ["ответ 0", "ответ 1", "ответ 2"]


# --- Директория и путь ------------------------------------------------------------


def test_log_query_creates_missing_directories(tmp_path, monkeypatch):
    """Вложенные отсутствующие каталоги создаются при первом обращении."""
    path = tmp_path / "a" / "b" / "queries.jsonl"
    _patch_log_path(monkeypatch, path)

    query_log_module.log_query("в", ["в"], [], "а")

    assert path.exists()
    entry = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert entry["question"] == "в"


# --- Отказоустойчивость ------------------------------------------------------------


def test_log_query_write_error_does_not_raise(log_path, capsys):
    """Ошибка записи (logs — файл, а не каталог) уходит в stderr, не бросает."""
    # делаем путь-родитель обычным файлом: os.makedirs упадёт с FileExistsError
    log_path.parent.write_text("not a directory", encoding="utf-8")

    # не должно быть исключения
    query_log_module.log_query("в", ["в"], FOUND, "а")

    captured = capsys.readouterr()
    assert "query_log" in captured.err


def test_log_query_missing_settings_does_not_raise(monkeypatch, capsys):
    """Настройки недоступны (load_settings бросает) — журнал не роняет вызов."""

    def broken_settings():
        raise RuntimeError("config недоступен")

    monkeypatch.setattr(query_log_module, "load_settings", broken_settings)

    query_log_module.log_query("в", ["в"], [], "а")

    captured = capsys.readouterr()
    assert "query_log" in captured.err


# --- Потокобезопасность ------------------------------------------------------------


def test_log_query_thread_safety_all_lines_valid(log_path):
    """Параллельная запись из нескольких потоков: все строки валидны, ни одна не потеряна."""
    n_threads, per_thread = 4, 5

    def worker(i: int):
        for j in range(per_thread):
            query_log_module.log_query(f"q{i}-{j}", [f"q{i}-{j}"], [], "a")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    entries = _read_entries(log_path)
    assert len(entries) == n_threads * per_thread
    questions = {e["question"] for e in entries}
    assert questions == {f"q{i}-{j}" for i in range(n_threads) for j in range(per_thread)}
