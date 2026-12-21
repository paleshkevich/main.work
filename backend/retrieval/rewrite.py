"""Query rewriting: извлечение поискового запроса из длинного письма (ToDo-13/03).

Сценарий ТЗ «длинное письмо-вопрос >16k токенов»: прямой dense-поиск по всему
тексту письма ухудшает релевантность (шум от формулировки письма). Перед
эмбеддингом LLM (тот же OpenAI-совместимый API, что и генерация ответа —
ADR-011, env LLM_BASE_URL/LLM_MODEL) извлекает краткий поисковый запрос; в
поиск уходит он (queries[0] в dense.py), исходный текст — в генерацию ответа
(routes.py), журнал queries.jsonl фиксирует фактически ушедший в поиск запрос
(SearchResult.queries).

Порог срабатывания — длина текста в символах: секция `rewrite.threshold_chars`
в backend/config.yaml, дефолт 2000. Короче порога — текст возвращается как
есть (rewriting не тратит tokens/seconds).

Ошибки пробрасываются как есть — HTTP-коды ставит routes.py:
- requests.RequestException (сеть/HTTP) -> 502 «Ollama недоступен»;
- ValueError при некорректном ответе LLM (пустой content) -> 500.
"""

import re

import requests as requests_lib
from llm_utils import is_context_overflow
from settings import load_settings

# Дефолт порога импортируется из settings.py (ToDo-22): единственное место
# хранения. Секция rewrite в config.yaml опциональна (отсутствие -> дефолт);
# некорректное значение -> ConfigError из Settings (fail-fast при старте).

# Промпт извлечения: краткий поисковый запрос без ответа и без пояснений.
EXTRACT_PROMPT = (
    "Ты — ассистент по базе документов. Ниже приведено письмо-вопрос. "
    "Извлеки из него краткий поисковый запрос на русском языке: 5-15 слов, "
    "отражающий суть того, что спрашивает автор письма. "
    "Ответь только самим запросом, без кавычек, без пояснений и без ответа "
    "на вопрос.\n\nПисьмо:\n"
)

# Таймаут вызова LLM на извлечение: длинное письмо читается дольше короткого.
REWRITE_TIMEOUT = 300

# Reasoning-блоки qwen3 (<think>...</think>) и ChatML-маркеры вырезаются из
# ответа так же, как в routes.py (_THINK_RE/_IM_TOKEN_RE).
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_IM_TOKEN_RE = re.compile(r"<\|im_(?:start|end)\|>")


def threshold_chars() -> int:
    """Порог длины (символы) из config.yaml `rewrite.threshold_chars`.

    Тонкий делегат к Settings (ToDo-22): парсинг в `_build_settings()` один
    раз, кэш `load_settings()`. Секция отсутствует -> дефолт; некорректное
    значение -> ConfigError (fail-fast при старте backend).
    """
    return load_settings().rewrite.threshold_chars


def question_max_chars() -> int:
    """Бюджет сжатого вопроса (символы) из `rewrite.question_max_chars` (ToDo-23).

    Тонкий делегат к Settings; секция/ключ отсутствует -> дефолт 1500,
    некорректное значение -> ConfigError (ToDo-22).
    """
    return load_settings().rewrite.question_max_chars


def _call_extract(content: str) -> str:
    """Один LLM-вызов извлечения запроса по готовому тексту письма."""
    s = load_settings()
    body = {
        "model": s.llm.model,
        "messages": [
            {"role": "user", "content": EXTRACT_PROMPT + content},
        ],
        "stream": False,
        "temperature": 0,
        "seed": 1,
        "max_tokens": s.llm.max_tokens,
        "think": False,
    }
    response = requests_lib.post(s.llm.chat_url, json=body, timeout=REWRITE_TIMEOUT)
    response.raise_for_status()
    data = response.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        content = None
    if not isinstance(content, str) or not content.strip():
        raise ValueError("LLM вернула некорректный ответ на извлечение запроса")
    # Reasoning-блоки (<think>...</think>) и ChatML-маркеры отрезаются, как в routes.py.
    return _THINK_RE.sub("", _IM_TOKEN_RE.sub("", content)).strip()


def extract_query(long_text: str) -> str:
    """Извлечь краткий поисковый запрос из длинного письма (ToDo-13/03).

    Перед отправкой в LLM текст сжимается `condense_question` до
    `rewrite.question_max_chars` (ToDo-23, ADR-017): длинное письмо с
    CSV/JSON/бинарным вложением не должно превышать контекст модели. При
    `400 exceed_context_size` — повтор с более сильным сжатием (половина
    бюджета, затем 200 символов).

    LLM-вызов через тот же OpenAI-совместимый API, что и генерация ответа
    (llm.chat_url из Settings, ADR-011): temperature=0, seed=1 —
    воспроизводимость; `think: false` — расширение Ollama против
    reasoning-блоков qwen3 (не-Ollama серверы поле игнорируют).
    """
    from .condense import condense_question

    max_chars = question_max_chars()
    attempts = [max_chars, max(1, max_chars // 2), 200]
    last_overflow = None
    for budget in attempts:
        content = condense_question(long_text, budget)
        try:
            return _call_extract(content)
        except requests_lib.exceptions.RequestException as exc:
            if not is_context_overflow(exc):
                raise
            last_overflow = exc
    raise last_overflow


def rewrite(text: str) -> str:
    """Обратная совместимость: прежнее имя заглушки (ToDo-09 -> ToDo-13)."""
    return extract_query(text)
