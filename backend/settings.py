"""Загрузка конфигурации backend из `config.yaml` с переопределением через env.

Источники конфигурации (ADR-005, ADR-009):
- `backend/config.yaml` — параметры подключений и моделей; единственный источник
  имени модели эмбеддингов и путей внутри контейнера (в `.env` не выносятся);
- переменная окружения `OLLAMA_LLM_MODEL` — единственное env-переопределение
  (`ollama.llm_model`); пустое или незаданное значение игнорируется.
"""

import os
import threading
from dataclasses import dataclass
from typing import Optional

import yaml

CONFIG_PATH = os.getenv("CONFIG_PATH", "/app/config.yaml")

LLM_MODEL_ENV = "OLLAMA_LLM_MODEL"


class ConfigError(Exception):
    """Понятная ошибка конфигурации: нет файла или отсутствует обязательный ключ."""


@dataclass
class OllamaSettings:
    host: str
    model: str
    llm_model: str

    @property
    def base_url(self) -> str:
        """Базовый URL Ollama: host задан вместе с портом (host.docker.internal:11434)."""
        return f"http://{self.host}"


@dataclass
class QdrantSettings:
    host: str
    port: int
    collection: str

    @property
    def url(self) -> str:
        """URL Qdrant: порт добавляется ровно один раз, без дублирования."""
        return f"http://{self.host}:{self.port}"


@dataclass
class DocsSettings:
    path: str


@dataclass
class Settings:
    ollama: OllamaSettings
    qdrant: QdrantSettings
    docs: DocsSettings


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


def _build_settings() -> Settings:
    """Собрать Settings из config.yaml (без кэша — внутренняя функция).

    Приоритет для `ollama.llm_model`: env `OLLAMA_LLM_MODEL` > `config.yaml`;
    пустое или незаданное env-значение игнорируется. `llm_model` может быть
    пустым — тогда /api/ask отвечает 501 (модель генерации не задана).
    """
    config = load_config()

    ollama_host = str(_require(config, "ollama", "host"))
    ollama_model = str(_require(config, "ollama", "model"))
    llm_model_value = config.get("ollama", {}).get("llm_model")
    llm_model = str(llm_model_value) if llm_model_value is not None else ""

    env_llm_model = os.getenv(LLM_MODEL_ENV)
    if env_llm_model and env_llm_model.strip():
        llm_model = env_llm_model.strip()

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

    docs_path = str(_require(config, "docs", "path"))

    return Settings(
        ollama=OllamaSettings(host=ollama_host, model=ollama_model, llm_model=llm_model),
        qdrant=QdrantSettings(
            host=qdrant_host, port=qdrant_port, collection=qdrant_collection
        ),
        docs=DocsSettings(path=docs_path),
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
