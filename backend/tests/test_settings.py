"""Тесты конфигурации backend/settings.py (Шаг 3: Конфиг и env).

Запуск из корня репозитория: python -m pytest backend/tests/test_settings.py -v

Схема соответствует ADR-011 (ToDo-02): секция `llm:` (base_url, model,
max_tokens), `qdrant.vector_size`; env `LLM_BASE_URL`/`LLM_MODEL` переопределяют
`llm.base_url`/`llm.model` (приоритет env > yaml, пустое/незаданное env — yaml).
"""
import builtins
import importlib
import os
import sys
import textwrap

import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import settings  # noqa: E402

# Исключения и функции берём через settings.<name>: тест
# test_config_path_default_is_app_config перезагружает модуль, и имена,
# захваченные из модуля до перезагрузки, указывали бы на устаревший объект.


@pytest.fixture(autouse=True)
def reset_settings_cache_fixture():
    """Изоляция тестов от кэша настроек: сброс до и после каждого теста.

    Тесты подменяют CONFIG_PATH через monkeypatch; без сброса кэша
    load_settings() вернул бы настройки, прочитанные предыдущим тестом.
    """
    settings.reset_settings_cache()
    yield
    settings.reset_settings_cache()


@pytest.fixture(autouse=True)
def clear_search_mode_env_fixture(monkeypatch):
    """Изоляция от внешнего SEARCH_MODE (ADR-015): тесты задают режим явно.

    Запускается до тела теста: monkeypatch.setenv SEARCH_MODE внутри теста
    срабатывает после этого fixture и не затирается.
    """
    monkeypatch.delenv(settings.SEARCH_MODE_ENV, raising=False)
    yield


@pytest.fixture()
def config_path(tmp_path, monkeypatch):
    path = os.path.join(str(tmp_path), "config.yaml")
    monkeypatch.setattr(settings, "CONFIG_PATH", path)
    return path


def write_config(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(textwrap.dedent(content))


def clear_llm_env(monkeypatch) -> None:
    """Убрать env-переопределения модели генерации (приоритет env > yaml)."""
    monkeypatch.delenv(settings.LLM_BASE_URL_ENV, raising=False)
    monkeypatch.delenv(settings.LLM_MODEL_ENV, raising=False)


FULL_CONFIG = """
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
      vector_size: 768
    docs:
      path: /data/md
"""


def test_load_settings_returns_sections(config_path, monkeypatch):
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    s = settings.load_settings()
    assert s.ollama.host == "host.docker.internal:11434"
    assert s.ollama.model == "embed-test-model"
    assert s.llm.base_url == "http://host.docker.internal:11434/v1"
    assert s.llm.model == "llm-test-model"
    assert s.llm.max_tokens == 2048
    assert s.qdrant.host == "qdrant"
    assert s.qdrant.port == 6333
    assert s.qdrant.collection == "docs"
    assert s.qdrant.vector_size == 768
    assert s.docs.path == "/data/md"


def test_env_overrides_llm_model_and_base_url(config_path, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "llama3:8b")
    monkeypatch.setenv("LLM_BASE_URL", "http://example.internal:9999/v1")
    write_config(config_path, FULL_CONFIG)
    s = settings.load_settings()
    assert s.llm.model == "llama3:8b"
    assert s.llm.base_url == "http://example.internal:9999/v1"
    # модель эмбеддингов через env не переопределяется (ADR-011)
    assert s.ollama.model == "embed-test-model"
    assert s.ollama.host == "host.docker.internal:11434"


def test_empty_env_uses_yaml(config_path, monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "")
    monkeypatch.setenv("LLM_BASE_URL", "   ")
    write_config(config_path, FULL_CONFIG)
    s = settings.load_settings()
    assert s.llm.model == "llm-test-model"
    assert s.llm.base_url == "http://host.docker.internal:11434/v1"


def test_unset_env_uses_yaml(config_path, monkeypatch):
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    s = settings.load_settings()
    assert s.llm.model == "llm-test-model"
    assert s.llm.base_url == "http://host.docker.internal:11434/v1"


def test_missing_required_key_raises_with_key_name(config_path, monkeypatch):
    clear_llm_env(monkeypatch)
    write_config(
        config_path,
        """
        llm:
          model: llm-test-model
          max_tokens: 2048
        ollama:
          host: host.docker.internal:11434
          model: embed-test-model
        qdrant:
          host: qdrant:6333
          port: 6333
        docs:
          path: /data/md
        """,
    )
    with pytest.raises(settings.ConfigError) as exc:
        settings.load_settings()
    assert "llm.base_url" in str(exc.value)


def test_missing_top_level_section_raises(config_path, monkeypatch):
    clear_llm_env(monkeypatch)
    write_config(
        config_path,
        """
        qdrant:
          host: qdrant:6333
          port: 6333
          collection: docs
          vector_size: 768
        docs:
          path: /data/md
        """,
    )
    with pytest.raises(settings.ConfigError) as exc:
        settings.load_settings()
    assert "ollama.host" in str(exc.value) or "ollama" in str(exc.value)


def test_qdrant_url_no_duplicated_port(config_path, monkeypatch):
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    s = settings.load_settings()
    assert s.qdrant.host == "qdrant"
    assert s.qdrant.url == "http://qdrant:6333"
    assert ":6333:6333" not in s.qdrant.url


def test_ollama_base_url(config_path, monkeypatch):
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    s = settings.load_settings()
    assert s.ollama.base_url == "http://host.docker.internal:11434"


def test_llm_chat_url_no_duplicated_slash(config_path, monkeypatch):
    """chat_url: базовый URL без хвостового слэша + /chat/completions."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    s = settings.load_settings()
    assert s.llm.chat_url == "http://host.docker.internal:11434/v1/chat/completions"


def test_config_path_default_is_app_config(monkeypatch):
    monkeypatch.delenv("CONFIG_PATH", raising=False)
    reloaded = importlib.reload(settings)
    try:
        assert reloaded.CONFIG_PATH == "/app/config.yaml"
    finally:
        importlib.reload(settings)  # вернуть исходное состояние модуля


def test_config_path_override(config_path, monkeypatch):
    assert settings.CONFIG_PATH == config_path
    write_config(config_path, FULL_CONFIG)
    clear_llm_env(monkeypatch)
    assert settings.load_config()["qdrant"]["collection"] == "docs"


def test_missing_config_file_raises(config_path):
    if os.path.exists(config_path):
        os.remove(config_path)
    with pytest.raises(settings.ConfigError) as exc:
        settings.load_config()
    assert config_path in str(exc.value)


def test_load_config_compat_for_indexer(config_path, monkeypatch):
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    config = settings.load_config()
    # indexer.py обращается к этим ключам напрямую через settings.load_config()
    assert config["qdrant"]["host"] and config["qdrant"]["port"]
    assert config["ollama"]["host"] and config["ollama"]["model"]


# --- Кэш настроек ---------------------------------------------------------------


def test_load_settings_cache_returns_same_object(config_path, monkeypatch):
    """Два вызова load_settings() возвращают один и тот же объект (identity)."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    first = settings.load_settings()
    second = settings.load_settings()
    assert first is second


def test_load_settings_cache_does_not_reread_file(config_path, monkeypatch):
    """Повторный вызов load_settings() не открывает config.yaml (мок builtins.open)."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    settings.load_settings()  # первый вызов читает файл и заполняет кэш

    real_open = builtins.open
    opened = []

    def counting_open(file, *args, **kwargs):
        opened.append(file)
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", counting_open)
    try:
        settings.load_settings()  # второй вызов — из кэша
    finally:
        monkeypatch.undo()

    assert opened == []  # файл не открывался ни разу

    # изменение файла на диске не влияет на кэшированные настройки
    write_config(config_path, FULL_CONFIG.replace("embed-test-model", "changed-model"))
    s = settings.load_settings()
    assert s.ollama.model == "embed-test-model"


def test_reset_settings_cache_rereads_config(config_path, monkeypatch):
    """reset_settings_cache() + изменённый CONFIG_PATH -> настройки читаются заново."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    first = settings.load_settings()
    assert first.ollama.model == "embed-test-model"

    settings.reset_settings_cache()

    # меняем содержимое того же config.yaml
    write_config(config_path, FULL_CONFIG.replace("embed-test-model", "new-embed-model"))
    second = settings.load_settings()
    assert second.ollama.model == "new-embed-model"
    assert second is not first


def test_reset_settings_cache_respects_new_config_path(config_path, tmp_path, monkeypatch):
    """Сброс кэша учитывает новую CONFIG_PATH (подмена пути через monkeypatch)."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    settings.load_settings()

    other_path = os.path.join(str(tmp_path), "other-config.yaml")
    write_config(
        other_path,
        """
        llm:
          base_url: http://other-host:11434/v1
          model: other-llm-model
          max_tokens: 512
        ollama:
          host: other-host:11434
          model: other-embed-model
        qdrant:
          host: qdrant:6333
          port: 6333
          collection: other-docs
          vector_size: 768
        docs:
          path: /data/md
        """,
    )
    monkeypatch.setattr(settings, "CONFIG_PATH", other_path)
    settings.reset_settings_cache()
    s = settings.load_settings()
    assert s.ollama.model == "other-embed-model"
    assert s.qdrant.collection == "other-docs"
    assert s.llm.model == "other-llm-model"


def test_build_settings_called_once_per_directory_index(config_path, monkeypatch):
    """Кэш: _build_settings вызывается один раз независимо от числа load_settings()."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)

    calls = []
    real_build = settings._build_settings

    def counting_build():
        calls.append(1)
        return real_build()

    monkeypatch.setattr(settings, "_build_settings", counting_build)
    for _ in range(5):
        s = settings.load_settings()
    assert len(calls) == 1
    assert s.ollama.model == "embed-test-model"


# --- SEARCH_MODE (ADR-015, ToDo-15) ---------------------------------------------


def test_search_mode_default_crag():
    """SEARCH_MODE не задан -> дефолт `crag` (DEFAULT_SEARCH_MODE)."""
    assert settings.search_mode() == "crag"


def test_search_mode_empty_env_is_crag(monkeypatch):
    """Пустое/из пробелов env SEARCH_MODE -> дефолт `crag`."""
    for raw in ("", "   "):
        monkeypatch.setenv(settings.SEARCH_MODE_ENV, raw)
        assert settings.search_mode() == "crag"


def test_search_mode_dense_and_hybrid(monkeypatch):
    """Валидные режимы dense/hybrid читаются из env как есть."""
    for mode in ("dense", "hybrid"):
        monkeypatch.setenv(settings.SEARCH_MODE_ENV, mode)
        assert settings.search_mode() == mode


def test_search_mode_normalized(monkeypatch):
    """Нормализация strip().lower(): `  HYBRID  ` -> `hybrid`."""
    monkeypatch.setenv(settings.SEARCH_MODE_ENV, "  HYBRID  ")
    assert settings.search_mode() == "hybrid"


def test_search_mode_invalid_raises_config_error(monkeypatch):
    """Значение вне SEARCH_MODES -> ConfigError с допустимыми значениями."""
    monkeypatch.setenv(settings.SEARCH_MODE_ENV, "rerank")
    with pytest.raises(settings.ConfigError) as exc:
        settings.search_mode()
    message = str(exc.value)
    assert settings.SEARCH_MODE_ENV in message
    for mode in settings.SEARCH_MODES:
        assert mode in message


def test_load_settings_search_mode(config_path, monkeypatch):
    """Settings.search.mode берётся из env SEARCH_MODE (SearchSettings)."""
    clear_llm_env(monkeypatch)
    monkeypatch.setenv(settings.SEARCH_MODE_ENV, "dense")
    write_config(config_path, FULL_CONFIG)
    s = settings.load_settings()
    assert s.search.mode == "dense"


def test_load_settings_search_mode_default(config_path, monkeypatch):
    """Без SEARCH_MODE Settings.search.mode — `crag`."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    s = settings.load_settings()
    assert s.search.mode == "crag"


def test_load_settings_invalid_search_mode_raises(config_path, monkeypatch):
    """Невалидный SEARCH_MODE -> ConfigError при load_settings() (fail-fast на старте)."""
    clear_llm_env(monkeypatch)
    monkeypatch.setenv(settings.SEARCH_MODE_ENV, "typo-mode")
    write_config(config_path, FULL_CONFIG)
    with pytest.raises(settings.ConfigError) as exc:
        settings.load_settings()
    assert settings.SEARCH_MODE_ENV in str(exc.value)


def test_explicit_search_section_in_yaml_ignored(config_path, monkeypatch):
    """Секция `search:` в config.yaml допустима, но режим берётся только из env
    SEARCH_MODE (ADR-015): yaml search.mode игнорируется, env не задан -> `crag`."""
    clear_llm_env(monkeypatch)
    write_config(
        config_path,
        FULL_CONFIG
        + """
    search:
      mode: dense
""",
    )
    s = settings.load_settings()
    assert s.search.mode == "crag"


# --- Секции crag/hybrid/rewrite в Settings (ToDo-22) -----------------------------
# FULL_CONFIG записан с отступом в 4 пробела — дописываемые секции в том же
# стиле, иначе yaml.safe_load падает на смешанных отступах.


def test_crag_settings_parsed_from_config(config_path, monkeypatch):
    """Секция crag парсится в Settings.crag (threshold/top_k/context_chunks)."""
    clear_llm_env(monkeypatch)
    write_config(
        config_path,
        FULL_CONFIG + "    crag:\n      threshold: 0.6\n      top_k: 12\n",
    )
    s = settings.load_settings()
    assert s.crag.threshold == 0.6
    assert s.crag.top_k == 12
    assert s.crag.context_chunks is None  # ключ не задан -> None (= limit)


def test_crag_settings_context_chunks_parsed(config_path, monkeypatch):
    """crag.context_chunks парсится как Optional[int]."""
    clear_llm_env(monkeypatch)
    write_config(
        config_path,
        FULL_CONFIG
        + "    crag:\n      threshold: 0.75\n      top_k: 20\n      context_chunks: 12\n",
    )
    s = settings.load_settings()
    assert s.crag.context_chunks == 12


def test_crag_settings_defaults_when_section_missing(config_path, monkeypatch):
    """Секция crag отсутствует -> дефолты 0.75/20/None (обратная совместимость)."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    s = settings.load_settings()
    assert s.crag.threshold == settings.DEFAULT_CRAG_THRESHOLD
    assert s.crag.top_k == settings.DEFAULT_CRAG_TOP_K
    assert s.crag.context_chunks is None


def test_crag_settings_invalid_threshold_raises(config_path, monkeypatch):
    """crag.threshold: -1 -> ConfigError (fail-fast, не молчаливый дефолт)."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG + "    crag:\n      threshold: -1\n")
    with pytest.raises(settings.ConfigError) as exc:
        settings.load_settings()
    assert "threshold" in str(exc.value)


def test_crag_settings_invalid_top_k_raises(config_path, monkeypatch):
    """crag.top_k: 0 -> ConfigError."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG + "    crag:\n      top_k: 0\n")
    with pytest.raises(settings.ConfigError):
        settings.load_settings()


def test_crag_settings_invalid_context_chunks_raises(config_path, monkeypatch):
    """crag.context_chunks: abc -> ConfigError."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG + "    crag:\n      context_chunks: abc\n")
    with pytest.raises(settings.ConfigError):
        settings.load_settings()


def test_hybrid_settings_parsed_from_config(config_path, monkeypatch):
    """Секция hybrid парсится в Settings.hybrid."""
    clear_llm_env(monkeypatch)
    write_config(
        config_path,
        FULL_CONFIG
        + "    hybrid:\n      dense_limit: 60\n      bm25_limit: 40\n      top_n: 6\n",
    )
    s = settings.load_settings()
    assert s.hybrid.dense_limit == 60
    assert s.hybrid.bm25_limit == 40
    assert s.hybrid.top_n == 6


def test_hybrid_settings_defaults_when_section_missing(config_path, monkeypatch):
    """Секция hybrid отсутствует -> дефолты 50/50/8."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    s = settings.load_settings()
    assert s.hybrid.dense_limit == settings.DEFAULT_DENSE_LIMIT
    assert s.hybrid.bm25_limit == settings.DEFAULT_BM25_LIMIT
    assert s.hybrid.top_n == settings.DEFAULT_TOP_N


def test_hybrid_settings_invalid_value_raises(config_path, monkeypatch):
    """hybrid.bm25_limit: x -> ConfigError."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG + "    hybrid:\n      bm25_limit: x\n")
    with pytest.raises(settings.ConfigError):
        settings.load_settings()


def test_rewrite_settings_parsed_from_config(config_path, monkeypatch):
    """Секция rewrite парсится в Settings.rewrite."""
    clear_llm_env(monkeypatch)
    write_config(
        config_path, FULL_CONFIG + "    rewrite:\n      threshold_chars: 1500\n"
    )
    s = settings.load_settings()
    assert s.rewrite.threshold_chars == 1500


def test_rewrite_settings_defaults_when_section_missing(config_path, monkeypatch):
    """Секция rewrite отсутствует -> дефолт 2000."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    s = settings.load_settings()
    assert s.rewrite.threshold_chars == settings.DEFAULT_THRESHOLD_CHARS


def test_rewrite_settings_invalid_value_raises(config_path, monkeypatch):
    """rewrite.threshold_chars: '0,75' (опечатка с запятой) -> ConfigError."""
    clear_llm_env(monkeypatch)
    write_config(
        config_path, FULL_CONFIG + '    rewrite:\n      threshold_chars: "0,75"\n'
    )
    with pytest.raises(settings.ConfigError):
        settings.load_settings()


def test_search_sections_cached_with_settings(config_path, monkeypatch):
    """Кэш покрывает и новые секции: повторный load_settings() — тот же объект."""
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG + "    crag:\n      threshold: 0.5\n      top_k: 7\n")
    first = settings.load_settings()
    second = settings.load_settings()
    assert first is second
    assert second.crag.threshold == 0.5


# --- Бюджеты длинного входа (ToDo-23, ADR-017) ---------------------------------


def test_llm_max_prompt_chars_parsed(config_path, monkeypatch):
    clear_llm_env(monkeypatch)
    write_config(
        config_path,
        FULL_CONFIG.replace(
            "      max_tokens: 2048\n",
            "      max_tokens: 2048\n      max_prompt_chars: 8000\n",
        ),
    )
    s = settings.load_settings()
    assert s.llm.max_prompt_chars == 8000


def test_llm_max_prompt_chars_default(config_path, monkeypatch):
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    s = settings.load_settings()
    assert s.llm.max_prompt_chars == settings.DEFAULT_MAX_PROMPT_CHARS


def test_llm_max_prompt_chars_invalid_raises(config_path, monkeypatch):
    clear_llm_env(monkeypatch)
    write_config(
        config_path,
        FULL_CONFIG.replace(
            "      max_tokens: 2048\n",
            "      max_tokens: 2048\n      max_prompt_chars: 0\n",
        ),
    )
    with pytest.raises(settings.ConfigError):
        settings.load_settings()


def test_rewrite_question_max_chars_parsed(config_path, monkeypatch):
    clear_llm_env(monkeypatch)
    write_config(
        config_path,
        FULL_CONFIG
        + "    rewrite:\n      threshold_chars: 2000\n      question_max_chars: 900\n",
    )
    s = settings.load_settings()
    assert s.rewrite.question_max_chars == 900


def test_rewrite_question_max_chars_default(config_path, monkeypatch):
    clear_llm_env(monkeypatch)
    write_config(config_path, FULL_CONFIG)
    s = settings.load_settings()
    assert s.rewrite.question_max_chars == settings.DEFAULT_QUESTION_MAX_CHARS


def test_rewrite_question_max_chars_invalid_raises(config_path, monkeypatch):
    clear_llm_env(monkeypatch)
    write_config(
        config_path,
        FULL_CONFIG + '    rewrite:\n      question_max_chars: "abc"\n',
    )
    with pytest.raises(settings.ConfigError):
        settings.load_settings()
