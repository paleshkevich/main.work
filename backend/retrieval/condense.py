"""Сжатие длинного входа вопроса до бюджета LLM (ToDo-23, ADR-017).

Format-agnostic: не угадывает форматы вложений (CSV-дневник, JSON, бинарный
хвост) — считает весь текст непрозрачным payload'ом и оставляет только
фрагменты, похожие на вопрос. Чистая функция, без сети и LLM.

Правила `condense_question(text, max_chars)`:
- `len(text) <= max_chars` -> текст не меняется (короткие вопросы не трогаем);
- непечатные/бинарные символы вычищаются (остаются `\\n`, `\\t`);
- текст режется на абзацы (пустая строка); отбираются абзацы-кандидаты с
  признаками вопроса: `?`, вопросительные слова (сколько, кто, как, ...),
  обращения (Здравствуйте, Вопрос к, Подскажите);
- отобранные абзацы склеиваются в исходном порядке до `max_chars` (обрезка по
  границе слова);
- если кандидатов нет — fallback head + tail.

Пример: Q26 (42 049 символов: вопрос 197 символов + дневник погоды) ->
первый абзац с вопросом.
"""

import re
import unicodedata
from typing import List, Set

# Вопросительные слова (по отдельным словам) и фразы-обращения (по подстроке).
_QUESTION_WORDS = frozenset(
    {
        "сколько",
        "кто",
        "что",
        "какой",
        "какая",
        "какое",
        "какие",
        "каков",
        "какова",
        "каково",
        "каковы",
        "как",
        "где",
        "когда",
        "почему",
        "зачем",
        "чей",
        "чья",
        "чьё",
        "чьи",
        "куда",
        "откуда",
        "каким",
        "здравствуйте",
        "подскажите",
        "скажите",
        "уважаемые",
        "интересует",
    }
)
_QUESTION_PHRASES = ("добрый день", "вопрос к", "прошу", "не могли бы")

_WORD_RE = re.compile(r"[а-яёa-z]+", re.IGNORECASE)
_HAS_QUESTION_MARK_RE = re.compile(r"\?")


def _clean(text: str) -> str:
    """Оставить печатные символы и переводы строк/табы (бинарный хвост — прочь)."""
    out: List[str] = []
    for ch in text:
        if ch in ("\n", "\t"):
            out.append(ch)
            continue
        category = unicodedata.category(ch)
        if category in ("Cc", "Cs", "Cn", "Co"):
            # управляющие/суррогаты/неприсвоенные/приватные -> пробел
            out.append(" ")
            continue
        out.append(ch)
    return "".join(out)


def _is_question(paragraph: str) -> bool:
    """Есть ли в абзаце признаки вопроса (а не строки данных/JSON/мусора)."""
    if _HAS_QUESTION_MARK_RE.search(paragraph):
        return True
    words: Set[str] = {w.lower() for w in _WORD_RE.findall(paragraph)}
    if words & _QUESTION_WORDS:
        return True
    low = paragraph.lower()
    return any(phrase in low for phrase in _QUESTION_PHRASES)


def _clip(text: str, max_chars: int) -> str:
    """Обрезать по границе слова (если пробел рядом), иначе по символу."""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    space = cut.rfind(" ")
    if space >= max_chars // 2:
        return cut[:space].rstrip()
    return cut.rstrip()


def _split_paragraphs(text: str) -> List[str]:
    """Абзацы по пустым строкам (одиночные переводы строк остаются внутри)."""
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def _head_tail(text: str, max_chars: int) -> str:
    """Fallback: начало + конец текста, если вопросительных фрагментов нет."""
    if len(text) <= max_chars:
        return text
    tail_len = max_chars // 3
    head_len = max_chars - tail_len - 5  # 5 = "\n...\n"
    if head_len <= 0:
        return _clip(text, max_chars)
    return text[:head_len].rstrip() + "\n...\n" + text[-tail_len:].lstrip()


def condense_question(text: str, max_chars: int) -> str:
    """Сжать длинный вход вопроса до `max_chars` (ToDo-23, ADR-017).

    Короткий текст возвращается без изменений (посимвольно). Длинный: чистка
    непечатных символов -> отбор абзацев-вопросов -> склейка до `max_chars` ->
    fallback head+tail, если вопросов не найдено -> cap по `max_chars`.
    """
    if max_chars <= 0:
        max_chars = 1
    if text is None:
        return ""
    if len(text) <= max_chars:
        return text
    cleaned = _clean(text)
    if len(cleaned) <= max_chars:
        return cleaned

    paragraphs = _split_paragraphs(cleaned)
    picked: List[str] = []
    total = 0
    for para in paragraphs:
        if not _is_question(para):
            continue
        add = len(para) + (2 if picked else 0)  # разделитель "\n\n"
        if total + add <= max_chars:
            picked.append(para)
            total += add
        elif not picked:
            # первый же абзац-вопрос длиннее бюджета — обрезать его
            picked.append(_clip(para, max_chars))
            break
        else:
            break
    if picked:
        result = "\n\n".join(picked)
        return _clip(result, max_chars)
    return _head_tail(cleaned, max_chars)
