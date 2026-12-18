"""Маршруты API (Шаг 6: API).

Контракты (общий префикс /api задаётся в main.py):
- GET  /api/health -> {status, qdrant: bool, ollama: bool};
- POST /api/index  -> {indexed_files, skipped_files, deleted_files, chunks};
- POST /api/search {query, limit=5} -> [{content, metadata, score}];
- POST /api/ask    {query, limit=5} -> {answer, sources: [{path, header, score}]}.

Коды ошибок:
- 422: пустой query (или из одних пробелов), limit вне 1..50 (pydantic);
- 502: Ollama/Qdrant/LLM недоступны (embed/search/generation) или LLM вернула
  некорректный ответ;
- 503: индексация уже выполняется (блокировка параллельного /api/index);
- 501: модель генерации не задана (пуста в config.yaml `llm.model` и env LLM_MODEL).

Подключения берутся из `settings.load_settings()` (config.yaml, ADR-005/009/011),
имена моделей в коде не хардкодятся. Генерация — OpenAI-совместимый
POST {llm.base_url}/chat/completions (ADR-011, ToDo-05); эмбеддинги — нативный
Ollama /api/embed. Пайплайн ADR-005: Парсер -> Backend -> Ollama -> Backend ->
Qdrant; каталог документов read-only (ADR-008).
"""

import re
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
from settings import Settings, load_settings
from vector_db import indexer

router = APIRouter()

# Одновременно может выполняться только одна индексация: повторный запрос
# /api/index получает 503, не запускаясь параллельно.
_index_lock = threading.Lock()

# Таймаут генерации LLM: генерация ответа может быть заметно дольше эмбеддингов.
LLM_TIMEOUT = 300

SYSTEM_PROMPT = (
    "Ты — ассистент по базе документов. Отвечай по-русски, кратко и точно, "
    "опираясь только на приведённый контекст. Если ответа в контексте нет — "
    "так и напиши: „В документах нет ответа“. Не выдумывай факты, "
    "не добавляй информацию извне."
)

# Reasoning-блок qwen3 (<think>...</think>) вырезается из ответа модели:
# think: false — расширение Ollama, не-Ollama серверы могут его игнорировать.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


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


def _generate_answer(s: Settings, context: str, question: str) -> str:
    """Генерация ответа: OpenAI-совместимый POST {llm.base_url}/chat/completions.

    Адрес подставляется проверяющими через LLM_BASE_URL и не обязан быть
    нативной Ollama, поэтому endpoint — /chat/completions, а не /api/generate
    (ADR-011, ToDo-05). temperature=0 и seed=1 — воспроизводимость; max_tokens —
    из config.yaml (llm.max_tokens). `think: false` — расширение Ollama для
    отключения reasoning у qwen3; строгие OpenAI-совместимые серверы игнорируют
    неизвестные поля. Ошибки сети/HTTP -> HTTP 502; ответ без choices или с
    пустым content -> HTTP 502. Reasoning-блоки <think>...</think> вырезаются.
    """
    body = {
        "model": s.llm.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Контекст:\n{context}\n\nВопрос: {question}"},
        ],
        "stream": False,
        "temperature": 0,
        "seed": 1,
        "max_tokens": s.llm.max_tokens,
        # Расширение Ollama: отключить reasoning у qwen3. Строгие
        # OpenAI-совместимые серверы игнорируют неизвестные поля.
        "think": False,
    }
    try:
        response = requests.post(s.llm.chat_url, json=body, timeout=LLM_TIMEOUT)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as exc:
        _raise_unavailable(exc, "LLM")
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        content = None
    if not isinstance(content, str) or not content.strip():
        raise HTTPException(status_code=502, detail="LLM вернула некорректный ответ")
    answer = _THINK_RE.sub("", content).strip()
    if not answer:
        raise HTTPException(status_code=502, detail="LLM вернула некорректный ответ")
    return answer


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    """Ответ на вопрос: top-k чанков -> контекст -> LLM /chat/completions.

    501 — модель генерации не задана; 502 — LLM/Qdrant недоступны или LLM
    вернула некорректный ответ. `sources` — ровно те чанки, которые вошли
    в контекст. Пустой результат поиска -> 200 с пояснением (контракт
    AskResponse сохранён), LLM не вызывается вовсе.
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
    answer = _generate_answer(s, context, body.query)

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
