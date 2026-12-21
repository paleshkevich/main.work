"""Тесты сжатия длинного входа вопроса (ToDo-23, ADR-017).

Запуск из корня репозитория: python -m pytest backend/tests/retrieval/test_condense.py -v
"""
import json
import os
import sys

BACKEND_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from retrieval.condense import condense_question  # noqa: E402

Q26_LIKE = (
    "Здравствуйте! Вопрос к институту такой. Сколько ночей было отработано на "
    "Отрезке-3М в 2016 году? Хочу сравнить со своими наблюдениями за погодой "
    "на даче, дневник прилагаю целиком, вдруг пригодится.\n\n"
    + "\n".join(
        f"{d:02d}.01.2023  утро {i % 20}, вечер -{i % 10}, давление 750, "
        "ветер северный 2 м/с. Облачно. Ничего примечательного."
        for i, d in enumerate(range(1, 300), start=1)
    )
)


def test_short_text_unchanged():
    """Короткий текст (<= max_chars) возвращается как есть."""
    text = "Сколько лет Плоскости?"
    assert condense_question(text, 100) == text


def test_q26_like_csv_tail_keeps_question_paragraph():
    """Q26-подобный вход: вопрос в первом абзаце, CSV-дневник отсекается."""
    assert len(Q26_LIKE) > 1500
    result = condense_question(Q26_LIKE, 1500)
    assert result.startswith("Здравствуйте! Вопрос к институту")
    assert "Сколько ночей было отработано" in result
    assert len(result) <= 1500
    assert "01.01.2023" not in result  # дневник-хвост не попал


def test_json_tail_kept_out():
    """JSON-вложение без признаков вопроса отсекается."""
    text = "Сколько ночей отработано?\n\n" + json.dumps(
        [{"day": i, "weather": "cloudy"} for i in range(500)]
    )
    result = condense_question(text, 200)
    assert result == "Сколько ночей отработано?"


def test_binary_tail_cleaned():
    """Бинарный/непечатный хвост вычищается; вопрос остаётся."""
    text = "Кто основал институт?\n\n" + "\x00\x01\x02\xff" * 500
    result = condense_question(text, 200)
    assert "Кто основал институт?" in result
    assert len(result) <= 200
    assert "\x00" not in result


def test_no_question_markers_head_tail_fallback():
    """Текст без признаков вопроса -> head+tail, длина <= max_chars."""
    text = "x" * 5000
    result = condense_question(text, 100)
    assert len(result) <= 100
    assert "..." in result


def test_empty_input():
    assert condense_question("", 100) == ""


def test_max_chars_cap_for_long_question_paragraph():
    """Первый абзац-вопрос длиннее бюджета -> обрезается по max_chars."""
    text = "Сколько " + "а" * 5000 + "?"
    result = condense_question(text, 100)
    assert len(result) <= 100
    assert result.startswith("Сколько")
