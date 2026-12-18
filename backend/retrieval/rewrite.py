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
from settings import load_config, load_settings

# Дефолт порога, если секция rewrite в config.yaml отсутствует (символы).
DEFAULT_THRESHOLD_CHARS = 2000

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

    Сырой dict из load_config(): секция Settings для rewrite не заводилась
    (ToDo-13/03 правит только слой retrieval). Конфиг недоступен/секция
    отсутствует -> DEFAULT_THRESHOLD_CHARS; кривое значение (не int / <= 0) —
    тоже дефолт: rewriting — оптимизация, а не обязательный путь, падать
    из-за неё нельзя.
    """
    try:
        node = load_config().get("rewrite")
        value = int(node.get("threshold_chars")) if isinstance(node, dict) else None
        return value if value and value > 0 else DEFAULT_THRESHOLD_CHARS
    except Exception:
        return DEFAULT_THRESHOLD_CHARS


def extract_query(long_text: str) -> str:
    """Извлечь краткий поисковый запрос из длинного письма (ToDo-13/03).

    LLM-вызов через тот же OpenAI-совместимый API, что и генерация ответа
    (llm.chat_url из Settings, ADR-011): temperature=0, seed=1 —
    воспроизводимость; `think: false` — расширение Ollama против
    reasoning-блоков qwen3 (не-Ollama серверы поле игнорируют).
    """
    s = load_settings()
    body = {
        "model": s.llm.model,
        "messages": [
            {"role": "user", "content": EXTRACT_PROMPT + long_text},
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


def rewrite(text: str) -> str:
    """Обратная совместимость: прежнее имя заглушки (ToDo-09 -> ToDo-13)."""
    return extract_query(text)
