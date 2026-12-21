"""Тесты query rewriting — извлечение запроса из длинного письма (ToDo-13/03).

Запуск из корня репозитория: python -m pytest backend/tests/retrieval/test_rewrite.py -v

Параметр порога `threshold_chars()` читается из секции `rewrite` config.yaml
через Settings (ToDo-22: парсинг в `_build_settings()`, кэш `load_settings()`).
Контракт (ToDo-22):
1. секция `rewrite` в конфиге -> значение из конфига;
2. секция отсутствует (валидный конфиг без `rewrite:`) -> DEFAULT_THRESHOLD_CHARS;
3. некорректное значение (<= 0 / не int) -> ConfigError (fail-fast);
4. файл конфига отсутствует -> ConfigError (load_settings, fail-fast).
`extract_query` — LLM-вызов: тестируется отдельно граничным случаем пустого
ответа (requests.post мокается, реальной сети нет).
"""
import os
import sys
from types import SimpleNamespace

import pytest
import requests as requests_lib

BACKEND_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import settings as settings_module  # noqa: E402
from retrieval import rewrite as rewrite_module  # noqa: E402

# Минимальный валидный конфиг (обязательные секции Settings, ToDo-22):
# секции crag/hybrid/rewrite опциональны — дописываются в сценариях.
VALID_CONFIG = """\
llm:
  base_url: http://host.docker.internal:11434/v1
  model: llm-test-model
  max_tokens: 2048
ollama:
  host: host.docker.internal:11434
  model: embed-test-model
qdrant:
  host: qdrant:6333
  port: 6333
  collection: docs
  vector_size: 1024
docs:
  path: /data/md
"""


def test_threshold_chars_read_from_config(monkeypatch, tmp_path):
    """Секция rewrite в config.yaml читается (threshold_chars) через Settings."""
    config = tmp_path / "config.yaml"
    config.write_text(
        VALID_CONFIG + "rewrite:\n  threshold_chars: 500\n", encoding="utf-8"
    )
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()

    assert rewrite_module.threshold_chars() == 500


def test_threshold_chars_defaults_when_section_missing(monkeypatch, tmp_path):
    """Секции rewrite нет в валидном конфиге -> дефолт 2000 (Settings)."""
    config = tmp_path / "config.yaml"
    config.write_text(VALID_CONFIG, encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()

    assert rewrite_module.threshold_chars() == settings_module.DEFAULT_THRESHOLD_CHARS


def test_threshold_chars_invalid_raises_config_error(monkeypatch, tmp_path):
    """Некорректные значения (<= 0 / не int) -> ConfigError (fail-fast, ToDo-22),
    а не молчаливый дефолт: опечатка в config.yaml видна при старте backend.
    Пустое значение (None в YAML) -> дефолт по контракту (не ошибка)."""
    config = tmp_path / "config.yaml"
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    for bad in ("0", "-100", "abc"):
        config.write_text(
            VALID_CONFIG + f"rewrite:\n  threshold_chars: {bad}\n", encoding="utf-8"
        )
        settings_module.reset_settings_cache()
        with pytest.raises(settings_module.ConfigError):
            rewrite_module.threshold_chars()

    # Пустое значение / отсутствие ключа -> дефолт (контракт ToDo-22)
    config.write_text(
        VALID_CONFIG + "rewrite:\n  threshold_chars:\n", encoding="utf-8"
    )
    settings_module.reset_settings_cache()
    assert rewrite_module.threshold_chars() == settings_module.DEFAULT_THRESHOLD_CHARS


def test_threshold_chars_config_file_missing_raises_config_error(monkeypatch):
    """Файл конфига отсутствует -> ConfigError из load_settings (fail-fast):
    чтение параметра больше не глотает ошибку отсутствия конфига (ToDo-22)."""
    monkeypatch.setattr(settings_module, "CONFIG_PATH", "/nonexistent/config.yaml")
    settings_module.reset_settings_cache()

    with pytest.raises(settings_module.ConfigError):
        rewrite_module.threshold_chars()


def test_question_max_chars_read_from_config(monkeypatch, tmp_path):
    """rewrite.question_max_chars из config.yaml (ToDo-23)."""
    config = tmp_path / "config.yaml"
    config.write_text(
        VALID_CONFIG + "rewrite:\n  threshold_chars: 500\n  question_max_chars: 700\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()

    assert rewrite_module.question_max_chars() == 700


def test_question_max_chars_default(monkeypatch, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(VALID_CONFIG, encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()

    assert (
        rewrite_module.question_max_chars()
        == settings_module.DEFAULT_QUESTION_MAX_CHARS
    )


def test_question_max_chars_invalid_raises(monkeypatch, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(VALID_CONFIG + "rewrite:\n  question_max_chars: 0\n", encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()

    with pytest.raises(settings_module.ConfigError):
        rewrite_module.question_max_chars()


def test_extract_query_condenses_long_text_before_llm(monkeypatch, valid_config_path):
    """Длинный вход сжимается condense_question до rewrite.question_max_chars
    перед отправкой в LLM (ToDo-23, ADR-017)."""
    captured = {}

    def fake_post(url, json=None, timeout=None, **kw):
        captured["content"] = json["messages"][0]["content"]
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"choices": [{"message": {"content": "краткий запрос"}}]},
        )

    monkeypatch.setattr(rewrite_module.requests_lib, "post", fake_post)
    long_text = "Сколько ночей отработано?\n\n" + "строка данных " * 2000
    assert rewrite_module.extract_query(long_text) == "краткий запрос"
    assert len(captured["content"]) < 3000  # сжато до бюджета (промпт + <=1500)


def test_extract_query_retries_on_context_overflow(monkeypatch, valid_config_path):
    """HTTP 400 exceed_context_size -> повтор с более сильным сжатием."""
    calls = []
    response = SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: {"choices": [{"message": {"content": "запрос"}}]},
    )

    def overflow_post(url, json=None, timeout=None, **kw):
        calls.append(json["messages"][0]["content"])
        if len(calls) == 1:
            err_resp = SimpleNamespace(status_code=400, text="exceed_context_size")
            raise requests_lib.exceptions.HTTPError("400", response=err_resp)
        return response

    monkeypatch.setattr(rewrite_module.requests_lib, "post", overflow_post)
    long_text = "Сколько " + "данные " * 5000 + "?"
    assert rewrite_module.extract_query(long_text) == "запрос"
    assert len(calls) == 2
    assert len(calls[1]) < len(calls[0])  # повтор сильнее сжат


# --- extract_query: граничный случай пустого ответа LLM --------------------------


@pytest.fixture
def valid_config_path(monkeypatch, tmp_path):
    """Валидный конфиг: extract_query читает Settings (llm.chat_url/max_tokens)
    через load_settings — fail-fast при отсутствии файла (ToDo-22)."""
    config = tmp_path / "config.yaml"
    config.write_text(VALID_CONFIG, encoding="utf-8")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", str(config))
    settings_module.reset_settings_cache()


def test_extract_query_empty_llm_answer_raises_value_error(
    monkeypatch, valid_config_path
):
    """Пустой content в ответе LLM -> ValueError (routes.py -> 500)."""
    response = SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: {"choices": [{"message": {"content": "   "}}]},
    )
    monkeypatch.setattr(rewrite_module.requests_lib, "post", lambda *a, **k: response)

    with pytest.raises(ValueError):
        rewrite_module.extract_query("длинное письмо про устройство института")


def test_extract_query_strips_think_blocks(monkeypatch, valid_config_path):
    """Reasoning-блоки qwen3 (<think>...</think>) вырезаются из ответа."""
    response = SimpleNamespace(
        raise_for_status=lambda: None,
        json=lambda: {
            "choices": [
                {"message": {"content": "<think>рассуждение</think>настройка qdrant"}}
            ]
        },
    )
    monkeypatch.setattr(rewrite_module.requests_lib, "post", lambda *a, **k: response)

    assert rewrite_module.extract_query("длинное письмо") == "настройка qdrant"
