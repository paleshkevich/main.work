"""Маршруты API (Шаг 6: API).

Контракты (общий префикс /api задаётся в main.py):
- GET  /api/health -> {status, qdrant: bool, ollama: bool};
- POST /api/index  -> {indexed_files, skipped_files, deleted_files, chunks};
- POST /api/search {query, limit=5} -> [{content, metadata, score}];
- POST /api/ask    {query, limit=5} -> {answer, sources: [{path, header, score}]}.

Коды ошибок:
- 422: пустой query (или из одних пробелов), limit вне 1..50 (pydantic);
- 502: Ollama или Qdrant недоступны (embed/generate/search);
- 503: индексация уже выполняется (блокировка параллельного /api/index);
- 501: модель генерации не задана (пуста в config.yaml `llm.model` и env LLM_MODEL).

Подключения берутся из `settings.load_settings()` (config.yaml, ADR-005/009),
имена моделей в коде не хардкодятся. Пайплайн ADR-005: Парсер -> Backend ->
Ollama -> Backend -> Qdrant; каталог документов read-only (ADR-008).
"""

import threading
from typing import Any, Dict, List

import requests
from fastapi import APIRouter, HTTPException

from models import (
    AskRequest,
    AskResponse,
    AskSource,
    HealthResponse,
    IndexResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)
from settings import load_settings
from vector_db import indexer

router = APIRouter()

# Одновременно может выполняться только одна индексация: повторный запрос
# /api/index получает 503, не запускаясь параллельно.
_index_lock = threading.Lock()

# Таймаут генерации LLM: генерация ответа может быть заметно дольше эмбеддингов.
LLM_TIMEOUT = 300

LLM_PROMPT_TEMPLATE = (
    "Ты — ассистент, отвечающий на вопросы по базе Markdown-документов. "
    "Отвечай на русском языке, опираясь только на приведённый контекст. "
    "Если контекста недостаточно для ответа, так и напиши.\n\n"
    "Контекст:\n{context}\n\nВопрос: {query}\n\nОтвет:"
)


def _qdrant_available() -> bool:
    """Проверка доступности Qdrant: любой сбой -> False (ответ health остаётся 200)."""
    try:
        indexer._get_client().get_collections()
        return True
    except Exception:
        return False


def _ollama_available() -> bool:
    """Проверка доступности Ollama (GET /): любой сбой -> False."""
    try:
        base_url = load_settings().ollama.base_url
        requests.get(base_url + "/", timeout=5)
        return True
    except Exception:
        return False


def _raise_unavailable(exc: Exception, service: str) -> None:
    """Преобразовать ошибку недоступного сервиса в HTTP 502."""
    raise HTTPException(status_code=502, detail=f"{service} недоступен: {exc}")


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Доступность сервисов. Ответ всегда 200: каждый сервис — отдельный bool."""
    return HealthResponse(
        status="ok",
        qdrant=_qdrant_available(),
        ollama=_ollama_available(),
    )


@router.post("/index", response_model=IndexResponse)
def index() -> IndexResponse:
    """Инкрементальная индексация каталога документов.

    Параллельные запуски блокируются: пока идёт индексация, повторный
    запрос получает 503. Ошибка Ollama/Qdrant -> 502.
    """
    if not _index_lock.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Индексация уже выполняется")
    try:
        s = load_settings()
        try:
            report = indexer.index_directory(s.docs.path)
        except (indexer.EmbeddingError, requests.exceptions.RequestException) as exc:
            _raise_unavailable(exc, "Ollama")
        except Exception as exc:
            _raise_unavailable(exc, "Qdrant")
        return IndexResponse(
            indexed_files=report.indexed_files,
            skipped_files=report.skipped_files,
            deleted_files=report.deleted_files,
            chunks=report.chunks,
        )
    finally:
        _index_lock.release()


def _search_chunks(query: str, limit: int) -> List[Dict[str, Any]]:
    """Общий шаг search/ask: эмбеддинг запроса (Ollama) -> поиск (Qdrant).

    Ошибки сервисов -> HTTP 502. Возвращает payload-словари точек
    ({content, metadata, score}) в порядке релевантности.
    """
    try:
        vectors = indexer.embed([query])
    except (indexer.EmbeddingError, requests.exceptions.RequestException) as exc:
        _raise_unavailable(exc, "Ollama")
    try:
        points = indexer.search(vectors[0], limit=limit)
    except Exception as exc:
        _raise_unavailable(exc, "Qdrant")
    results: List[Dict[str, Any]] = []
    for point in points:
        payload = point.payload if isinstance(point.payload, dict) else {}
        metadata = payload.get("metadata")
        results.append(
            {
                "content": str(payload.get("content", "")),
                "metadata": metadata if isinstance(metadata, dict) else {},
                "score": float(point.score) if point.score is not None else 0.0,
            }
        )
    return results


@router.post("/search", response_model=SearchResponse)
def search_endpoint(body: SearchRequest) -> SearchResponse:
    """Векторный поиск: top-k чанков с content, metadata и score."""
    return [SearchResultItem(**item) for item in _search_chunks(body.query, body.limit)]


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    """Ответ на вопрос: top-k чанков -> промпт -> Ollama /api/generate (stream: false).

    501 — модель генерации не задана; 502 — Ollama/Qdrant недоступны.
    `sources` — ровно те чанки, которые вошли в промпт.
    Пустой результат поиска -> 200 с пояснением (контракт AskResponse
    сохранён), Ollama /api/generate не вызывается вовсе.
    """
    s = load_settings()
    llm_model = s.llm.model
    if not llm_model or not llm_model.strip():
        raise HTTPException(
            status_code=501,
            detail="Модель генерации не задана (llm.model в config.yaml "
            "или env LLM_MODEL)",
        )

    chunks = _search_chunks(body.query, body.limit)
    if not chunks:
        # Пустой результат поиска — не ошибка запроса: 200 с понятным answer
        # и sources=[] (фронтенд пропускает блок «Источники»), генерация LLM
        # не выполняется вовсе.
        return AskResponse(
            answer=(
                "По запросу ничего не найдено в базе документов. "
                "Попробуйте переформулировать вопрос или выполните индексацию."
            ),
            sources=[],
        )
    context = "\n\n---\n\n".join(
        f"[{c['metadata'].get('path', '')} | {c['metadata'].get('header', '')}]\n{c['content']}"
        for c in chunks
    )
    prompt = LLM_PROMPT_TEMPLATE.format(context=context, query=body.query)

    try:
        response = requests.post(
            f"{s.ollama.base_url}/api/generate",
            json={
                "model": llm_model,
                "prompt": prompt,
                "stream": False,
            },
            timeout=LLM_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as exc:
        _raise_unavailable(exc, "Ollama")
    answer = data.get("response")
    if not isinstance(answer, str) or not answer.strip():
        raise HTTPException(status_code=502, detail="Ollama вернула некорректный ответ /api/generate")

    return AskResponse(
        answer=answer,
        sources=[
            AskSource(
                path=str(c["metadata"].get("path", "")),
                header=str(c["metadata"].get("header", "")),
                score=c["score"],
            )
            for c in chunks
        ],
    )
