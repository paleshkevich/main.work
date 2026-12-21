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

# --- Дефолты параметров поиска (ToDo-22) ----------------------------------------
# Единственное место хранения дефолтов секций crag/hybrid/rewrite config.yaml:
# модули retrieval импортируют отсюда. Отсутствие секции -> дефолт (секции
# опциональны, обратная совместимость); некорректное значение -> ConfigError
# (fail-fast, как qdrant.port).

DEFAULT_CRAG_THRESHOLD = 0.75  # порог Cosine score top-1 (round1=dense)
DEFAULT_CRAG_TOP_K = 20  # размер пула кандидатов round2
# context_chunks (чанков в промпт после round2) без дефолта: None = limit (ToDo-21)

DEFAULT_DENSE_LIMIT = 50  # кандидатов из dense-выдачи (hybrid)
DEFAULT_BM25_LIMIT = 50  # кандидатов из BM25-выдачи (hybrid)
DEFAULT_TOP_N = 8  # чанков в промпт после fusion (hybrid)

DEFAULT_THRESHOLD_CHARS = 2000  # порог query rewriting (символы)
DEFAULT_QUESTION_MAX_CHARS = 1500  # бюджет сжатого вопроса для LLM (ToDo-23)
DEFAULT_MAX_PROMPT_CHARS = 16000  # бюджет промпта генерации, символы (ToDo-23)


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
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS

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
class CragSettings:
    """Параметры crag (ToDo-13/07, ToDo-21): порог round1 и пул round2.

    `context_chunks` — чанков в промпт после round2; None = дефолт `limit`
    (усечение до запрошенного размера контекста, ToDo-21).
    """

    threshold: float
    top_k: int
    context_chunks: Optional[int]


@dataclass
class HybridSettings:
    """Параметры hybrid (ToDo-13/05): размеры prefetch и усечение fusion."""

    dense_limit: int
    bm25_limit: int
    top_n: int


@dataclass
class RewriteSettings:
    """Порог query rewriting и бюджет сжатого вопроса (ToDo-13/03, ToDo-23)."""

    threshold_chars: int
    question_max_chars: int = DEFAULT_QUESTION_MAX_CHARS


@dataclass
class Settings:
    ollama: OllamaSettings
    llm: LlmSettings
    qdrant: QdrantSettings
    docs: DocsSettings
    search: SearchSettings
    logs: LogsSettings
    crag: CragSettings
    hybrid: HybridSettings
    rewrite: RewriteSettings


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


def _blank(raw) -> bool:
    """Пустое значение: ключ отсутствует (None) или строка из одних пробелов."""
    return raw is None or (isinstance(raw, str) and not raw.strip())


def _opt_int(node: dict, key: str, default: int) -> int:
    """Опциональный int: отсутствие/пусто -> default; некорректное -> ConfigError."""
    raw = node.get(key)
    if _blank(raw):
        return default
    try:
        val = int(raw)
    except (TypeError, ValueError):
        raise ConfigError(
            f"Ключ {key} в {CONFIG_PATH} должен быть целым числом, получено: {raw!r}"
        )
    if val <= 0:
        raise ConfigError(f"Ключ {key} в {CONFIG_PATH} должен быть > 0, получено: {val}")
    return val


def _opt_float(node: dict, key: str, default: float) -> float:
    """Опциональный float: отсутствие/пусто -> default; некорректное -> ConfigError."""
    raw = node.get(key)
    if _blank(raw):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise ConfigError(
            f"Ключ {key} в {CONFIG_PATH} должен быть числом, получено: {raw!r}"
        )
    if val <= 0:
        raise ConfigError(f"Ключ {key} в {CONFIG_PATH} должен быть > 0, получено: {val}")
    return val


def _opt_int_nullable(node: dict, key: str, default: Optional[int]) -> Optional[int]:
    """Опциональный int с nullable-default (None = не задано)."""
    raw = node.get(key)
    if _blank(raw):
        return default
    try:
        val = int(raw)
    except (TypeError, ValueError):
        raise ConfigError(
            f"Ключ {key} в {CONFIG_PATH} должен быть целым числом, получено: {raw!r}"
        )
    if val <= 0:
        raise ConfigError(f"Ключ {key} в {CONFIG_PATH} должен быть > 0, получено: {val}")
    return val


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
    # Бюджет промпта генерации (ToDo-23): опционален, по умолчанию 16000.
    llm_max_prompt_chars = _opt_int(
        config.get("llm") if isinstance(config.get("llm"), dict) else {},
        "max_prompt_chars",
        DEFAULT_MAX_PROMPT_CHARS,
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

    # Параметры поиска (ToDo-22): секции crag/hybrid/rewrite опциональны —
    # отсутствие -> дефолты (обратная совместимость со старыми конфигами);
    # некорректное значение -> ConfigError (fail-fast, как qdrant.port).
    crag_node = config.get("crag")
    if isinstance(crag_node, dict) and crag_node:
        crag_threshold = _opt_float(crag_node, "threshold", DEFAULT_CRAG_THRESHOLD)
        crag_top_k = _opt_int(crag_node, "top_k", DEFAULT_CRAG_TOP_K)
        crag_context = _opt_int_nullable(crag_node, "context_chunks", None)
    else:
        crag_threshold, crag_top_k, crag_context = (
            DEFAULT_CRAG_THRESHOLD,
            DEFAULT_CRAG_TOP_K,
            None,
        )

    hybrid_node = config.get("hybrid")
    if isinstance(hybrid_node, dict) and hybrid_node:
        hybrid_dense = _opt_int(hybrid_node, "dense_limit", DEFAULT_DENSE_LIMIT)
        hybrid_bm25 = _opt_int(hybrid_node, "bm25_limit", DEFAULT_BM25_LIMIT)
        hybrid_top_n = _opt_int(hybrid_node, "top_n", DEFAULT_TOP_N)
    else:
        hybrid_dense, hybrid_bm25, hybrid_top_n = (
            DEFAULT_DENSE_LIMIT,
            DEFAULT_BM25_LIMIT,
            DEFAULT_TOP_N,
        )

    rewrite_node = config.get("rewrite")
    if isinstance(rewrite_node, dict) and rewrite_node:
        rewrite_threshold = _opt_int(
            rewrite_node, "threshold_chars", DEFAULT_THRESHOLD_CHARS
        )
        rewrite_question_max = _opt_int(
            rewrite_node, "question_max_chars", DEFAULT_QUESTION_MAX_CHARS
        )
    else:
        rewrite_threshold = DEFAULT_THRESHOLD_CHARS
        rewrite_question_max = DEFAULT_QUESTION_MAX_CHARS

    return Settings(
        ollama=OllamaSettings(host=ollama_host, model=ollama_model),
        llm=LlmSettings(
            base_url=llm_base_url,
            model=llm_model,
            max_tokens=llm_max_tokens,
            max_prompt_chars=llm_max_prompt_chars,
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
        crag=CragSettings(
            threshold=crag_threshold, top_k=crag_top_k, context_chunks=crag_context
        ),
        hybrid=HybridSettings(
            dense_limit=hybrid_dense, bm25_limit=hybrid_bm25, top_n=hybrid_top_n
        ),
        rewrite=RewriteSettings(
            threshold_chars=rewrite_threshold,
            question_max_chars=rewrite_question_max,
        ),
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
