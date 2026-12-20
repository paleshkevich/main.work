"""Загрузка конфигурации backend из `config.yaml` с переопределением через env.

Источники конфигурации (ADR-005, ADR-009, ADR-011, ADR-015):
- `backend/config.yaml` — параметры подключений и моделей; единственный источник
  имени модели эмбеддингов и путей внутри контейнера (в `.env` не выносятся);
- переменные окружения `LLM_BASE_URL`/`LLM_MODEL` — адрес и имя модели генерации
  (секция `llm:`); приоритет env > yaml, пустое или незаданное env-значение —
  берётся из yaml;
- переменная окружения `SEARCH_MODE` — вариант поиска (`retrieval.search`,
  ADR-015): `crag` (дефолт) | `dense` | `hybrid`; неизвестное значение —
  `ConfigError` (fail-fast при старте).
"""

import os
import threading
from dataclasses import dataclass
from typing import Optional

import yaml

CONFIG_PATH = os.getenv("CONFIG_PATH", "/app/config.yaml")

LLM_BASE_URL_ENV = "LLM_BASE_URL"
LLM_MODEL_ENV = "LLM_MODEL"

SEARCH_MODE_ENV = "SEARCH_MODE"
DEFAULT_SEARCH_MODE = "crag"
SEARCH_MODES = ("crag", "dense", "hybrid")


class ConfigError(Exception):
    """Понятная ошибка конфигурации: нет файла или отсутствует обязательный ключ."""


@dataclass
class OllamaSettings:
    host: str
    model: str

    @property
    def base_url(self) -> str:
        """Базовый URL Ollama: host задан вместе с портом (host.docker.internal:11434)."""
        return f"http://{self.host}"


@dataclass
class LlmSettings:
    """Модель генерации через OpenAI-совместимый API (ADR-011).

    `max_tokens` — лимит токенов ответа, из config.yaml (llm.max_tokens),
    без хардкода (ToDo-05).
    """

    base_url: str
    model: str
    max_tokens: int

    @property
    def chat_url(self) -> str:
        """URL chat/completions: базовый URL без хвостового слэша + /chat/completions."""
        return f"{self.base_url.rstrip('/')}/chat/completions"


@dataclass
class QdrantSettings:
    host: str
    port: int
    collection: str
    vector_size: int

    @property
    def url(self) -> str:
        """URL Qdrant: порт добавляется ровно один раз, без дублирования."""
        return f"http://{self.host}:{self.port}"


@dataclass
class DocsSettings:
    path: str


@dataclass
class SearchSettings:
    """Вариант поиска (ADR-015): env `SEARCH_MODE`, дефолт `crag`."""

    mode: str


@dataclass
class LogsSettings:
    """Журнал запросов logs/queries.jsonl (ТЗ, ToDo-07)."""

    path: str


@dataclass
class Settings:
    ollama: OllamaSettings
    llm: LlmSettings
    qdrant: QdrantSettings
    docs: DocsSettings
    search: SearchSettings
    logs: LogsSettings


def load_config() -> dict:
    """Загрузка конфигурации из YAML-файла по пути CONFIG_PATH.

    Сохранена для совместимости с `vector_db/indexer.py`.
    """
    if not os.path.exists(CONFIG_PATH):
        raise ConfigError(
            f"Файл конфигурации не найден: {CONFIG_PATH} "
            f"(путь задаётся переменной CONFIG_PATH, по умолчанию /app/config.yaml)"
        )
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ConfigError(f"Файл {CONFIG_PATH} не содержит YAML-словарь с настройками")
    return config


def _require(config: dict, *keys: str):
    """Получить вложенное значение по цепочке ключей или упасть с именем ключа."""
    node = config
    walked = []
    for key in keys:
        walked.append(key)
        if not isinstance(node, dict):
            raise ConfigError(
                f"В {CONFIG_PATH} отсутствует обязательный ключ: {'.'.join(walked)}"
            )
        value = node.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            raise ConfigError(
                f"В {CONFIG_PATH} отсутствует обязательный ключ: {'.'.join(walked)}"
            )
        node = value
    return node


def _strip_port(host: str) -> str:
    """Отрезать порт от host, чтобы не задвоить его с полем port (qdrant:6333:6333)."""
    host = host.strip()
    if ":" in host:
        head, _, tail = host.rpartition(":")
        if tail.isdigit():
            return head
    return host


def _nonempty_env(name: str) -> Optional[str]:
    """Непустое env-значение (None, если переменная не задана или из одних пробелов)."""
    value = os.getenv(name)
    if value and value.strip():
        return value.strip()
    return None


def search_mode() -> str:
    """Вариант поиска из env `SEARCH_MODE` (ADR-015), нормализация strip().lower().

    Незаданное или пустое env — дефолт `DEFAULT_SEARCH_MODE` (`crag`).
    Значение вне `SEARCH_MODES` — `ConfigError` с допустимыми значениями
    (fail-fast: опечатка не даёт молчаливый неверный поиск).
    """
    raw = os.getenv(SEARCH_MODE_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_SEARCH_MODE
    mode = raw.strip().lower()
    if mode not in SEARCH_MODES:
        raise ConfigError(
            f"Переменная окружения {SEARCH_MODE_ENV}={raw!r} недопустима. "
            f"Допустимые значения: {', '.join(SEARCH_MODES)} "
            f"(по умолчанию — {DEFAULT_SEARCH_MODE})"
        )
    return mode


def _build_settings() -> Settings:
    """Собрать Settings из config.yaml (без кэша — внутренняя функция).

    Приоритет для модели генерации: env `LLM_BASE_URL`/`LLM_MODEL` > `llm.*`
    из config.yaml; пустое или незаданное env-значение — дефолт из yaml.
    Модель эмбеддингов (`ollama.model`) и пути контейнера из env не
    переопределяются (ADR-011). Вариант поиска — env `SEARCH_MODE` (ADR-015).
    """
    config = load_config()

    ollama_host = str(_require(config, "ollama", "host"))
    ollama_model = str(_require(config, "ollama", "model"))

    llm_base_url = _nonempty_env(LLM_BASE_URL_ENV) or str(
        _require(config, "llm", "base_url")
    )
    llm_model = _nonempty_env(LLM_MODEL_ENV) or str(_require(config, "llm", "model"))

    llm_max_tokens_raw = _require(config, "llm", "max_tokens")
    try:
        llm_max_tokens = int(llm_max_tokens_raw)
    except (TypeError, ValueError):
        raise ConfigError(
            f"Ключ llm.max_tokens в {CONFIG_PATH} должен быть целым числом, "
            f"получено: {llm_max_tokens_raw!r}"
        )

    qdrant_host = _strip_port(str(_require(config, "qdrant", "host")))
    qdrant_port_raw = _require(config, "qdrant", "port")
    try:
        qdrant_port = int(qdrant_port_raw)
    except (TypeError, ValueError):
        raise ConfigError(
            f"Ключ qdrant.port в {CONFIG_PATH} должен быть целым числом, "
            f"получено: {qdrant_port_raw!r}"
        )
    qdrant_collection = str(_require(config, "qdrant", "collection"))
    qdrant_vector_size_raw = _require(config, "qdrant", "vector_size")
    try:
        qdrant_vector_size = int(qdrant_vector_size_raw)
    except (TypeError, ValueError):
        raise ConfigError(
            f"Ключ qdrant.vector_size в {CONFIG_PATH} должен быть целым числом, "
            f"получено: {qdrant_vector_size_raw!r}"
        )

    docs_path = str(_require(config, "docs", "path"))

    # Журнал запросов (ToDo-07): секция опциональна, чтобы старые конфиги без
    # `logs:` продолжали работать; дефолт — относительный logs/queries.jsonl
    # (в контейнере задаётся /app/logs/queries.jsonl).
    logs_node = config.get("logs")
    logs_path = "logs/queries.jsonl"
    if isinstance(logs_node, dict) and logs_node.get("path"):
        logs_path = str(logs_node["path"])

    return Settings(
        ollama=OllamaSettings(host=ollama_host, model=ollama_model),
        llm=LlmSettings(
            base_url=llm_base_url,
            model=llm_model,
            max_tokens=llm_max_tokens,
        ),
        qdrant=QdrantSettings(
            host=qdrant_host,
            port=qdrant_port,
            collection=qdrant_collection,
            vector_size=qdrant_vector_size,
        ),
        docs=DocsSettings(path=docs_path),
        search=SearchSettings(mode=search_mode()),
        logs=LogsSettings(path=logs_path),
    )


# --- Кэш настроек -------------------------------------------------------------

_settings_cache: Optional[Settings] = None
_settings_lock = threading.Lock()


def load_settings() -> Settings:
    """Считать и закэшировать настройки; повторные вызовы — из кэша.

    `CONFIG_PATH` читается при первом обращении (не на импорте), поэтому
    тесты могут подменить путь через monkeypatch. Изменение `CONFIG_PATH`
    требует явного `reset_settings_cache()`.
    """
    global _settings_cache
    if _settings_cache is not None:
        return _settings_cache
    with _settings_lock:
        if _settings_cache is None:
            _settings_cache = _build_settings()
        return _settings_cache


def reset_settings_cache() -> None:
    """Сброс кэша (тесты, смена CONFIG_PATH).

    Консистентно с `indexer._reset_client()`: после сброса настроек и клиента
    `_get_client()` пересоздаётся из свежих настроек.
    """
    global _settings_cache
    with _settings_lock:
        _settings_cache = None
