"""Общие помощники LLM-вызовов (ToDo-23, ADR-017).

`is_context_overflow(exc)` отличает ошибку «вход не влез в контекст модели»
(HTTP 400 Ollama/OpenAI-совместимого сервера) от сетевой/прочей ошибки:
раньше routes.py мапил любую `RequestException` в 502 «LLM недоступен»,
из-за чего Q26 выглядел как отказ сервиса. Теперь вызывающий код может
повторить запрос с более сильным сжатием входа.
"""

import requests as requests_lib

# Маркеры тела ответа 400 при превышении контекста (Ollama: exceed_context_size_error,
# OpenAI-совместимые: maximum context length / context_length_exceeded).
_OVERFLOW_MARKERS = (
    "exceed_context_size",
    "context size",
    "context length",
    "context_length",
    "maximum context",
    "too many tokens",
)


def is_context_overflow(exc: Exception) -> bool:
    """True, если exc — HTTP 400 с признаком превышения контекста модели."""
    if not isinstance(exc, requests_lib.exceptions.RequestException):
        return False
    response = getattr(exc, "response", None)
    if response is None or getattr(response, "status_code", None) != 400:
        return False
    text = (getattr(response, "text", None) or str(getattr(exc, "response", "")) or "")
    low = str(text).lower()
    return any(marker in low for marker in _OVERFLOW_MARKERS)
