"""Pydantic-схемы API (Шаг 6: API).

Контракты эндпоинтов (префикс /api добавляется в routes.py):
- GET  /api/health -> HealthResponse {status, qdrant: bool, ollama: bool};
- POST /api/index  -> IndexResponse {indexed_files, skipped_files,
  deleted_files, chunks};
- POST /api/search -> SearchRequest {query, limit=8} ->
  [{content, metadata, score}];
- POST /api/ask    -> AskRequest {query, limit=8} -> {answer, sources}.

Валидация тела запросов: query непустой (не только из пробелов), limit
в диапазоне 1..50; нарушение -> HTTP 422. Дефолт limit 8 (ToDo-21) —
«чанков в промпт», выровнен с контрактом /ask (_ask_core limit=8):
limit значит одно и то же во всех режимах поиска (dense/hybrid/crag,
ADR-016).
"""

from typing import Any, Dict, List

from pydantic import BaseModel, Field, field_validator

__all__ = [
    "AskRequest",
    "AskResponse",
    "AskSource",
    "HealthResponse",
    "IndexResponse",
    "SearchRequest",
    "SearchResponse",
    "SearchResultItem",
]


class HealthResponse(BaseModel):
    """Доступность сервисов; каждый сервис — отдельный bool (ответ всегда 200)."""

    status: str = Field(..., description="Статус самого API: ok, если запрос обработан")
    qdrant: bool = Field(..., description="Qdrant доступен")
    ollama: bool = Field(..., description="Ollama доступна")
    search_mode: str = Field(
        ...,
        description="Активный вариант поиска (env SEARCH_MODE, ADR-015): crag | dense | hybrid",
    )


class IndexResponse(BaseModel):
    """Итог инкрементальной индексации каталога документов."""

    indexed_files: int = Field(..., ge=0, description="Файлов записано в Qdrant")
    skipped_files: int = Field(..., ge=0, description="Файлов пропущено без изменений")
    deleted_files: int = Field(..., ge=0, description="Файлов удалено (исчезли из каталога)")
    chunks: int = Field(..., ge=0, description="Чанков записано")


class SearchRequest(BaseModel):
    """Тело /api/search и /api/ask: непустой запрос и лимит 1..50."""

    query: str = Field(..., min_length=1, description="Вопрос или поисковый запрос")
    limit: int = Field(default=8, ge=1, le=50, description="Сколько чанков вернуть (1..50)")

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, value: str) -> str:
        """Пустая строка и строка из одних пробелов запрещены (HTTP 422)."""
        if not value.strip():
            raise ValueError("query не может быть пустым или состоять только из пробелов")
        return value


class SearchResultItem(BaseModel):
    """Один результат поиска: payload Qdrant (content + metadata) и score."""

    content: str = Field(..., description="Текст чанка")
    metadata: Dict[str, Any] = Field(
        ..., description="metadata чанка: path, header, chunk_idx, file_hash"
    )
    score: float = Field(..., description="Релевантность (косинусная близость)")


SearchResponse = List[SearchResultItem]
"""Ответ /api/search — список SearchResultItem."""


class AskRequest(SearchRequest):
    """Тело /api/ask: те же поля, что у /api/search (query + limit)."""


class AskSource(BaseModel):
    """Источник ответа: чанк, вошедший в промпт генерации."""

    path: str = Field(..., description="Путь исходного документа")
    header: str = Field(..., description="Заголовок секции чанка")
    score: float = Field(..., description="Релевантность чанка")


class AskResponse(BaseModel):
    """Ответ /api/ask: сгенерированный текст и использованные чанки."""

    answer: str = Field(..., description="Ответ модели генерации")
    sources: List[AskSource] = Field(..., description="Чанки, переданные в промпт")
