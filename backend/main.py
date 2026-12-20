"""HTTP API backend (Шаг 6: API).

Маршруты вынесены в `routes.py`; здесь — сборка приложения FastAPI:
JSON-API под префиксом `/api`, контрактный `POST /ask` (text/plain,
ТЗ/ADR-012) в корне приложения, и глобальный обработчик ошибок: любые
непойманные исключения превращаются в JSON 500 без трейсбека в теле
ответа (но логируются).

При старте (lifespan, ADR-013) выполняется инкрементальная индексация
`docs/`: uvicorn не принимает соединения, пока lifespan startup не
завершится, поэтому прогрев eval не попадает на недоиндексированное
состояние. Ошибка индексации приложение не валит — degraded-режим.
"""

import asyncio
import os
from contextlib import asynccontextmanager

import vector_db.indexer as indexer
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from routes import plain_router, router
from settings import load_settings, search_mode

SKIP_INDEX_ENV = "SKIP_INDEX_AT_STARTUP"


def index_at_startup() -> None:
    """Инкрементальная индексация docs/ при старте приложения (ADR-013).

    Блокирующий вызов `indexer.index_directory` — запускается из lifespan
    через `run_in_executor` (см. `lifespan`). Инкрементальность обеспечивает
    сам indexer: перезапуск без изменений — быстрая проверка хешей (skipped).

    - env `SKIP_INDEX_AT_STARTUP=1` — пропуск (только dev/отладка);
    - любая ошибка индексации (Qdrant/Ollama недоступны и т.п.) не валит
      приложение: лог в stdout, работа в degraded-режиме (индексацию можно
      запустить вручную через POST /api/index).
    """
    if os.getenv(SKIP_INDEX_ENV, "").strip() == "1":
        print("[startup] SKIP_INDEX_AT_STARTUP=1 — индексация пропущена", flush=True)
        return
    try:
        settings = load_settings()
        report = indexer.index_directory(settings.docs.path)
        print(
            "[startup] Индексация завершена: "
            f"indexed_files={report.indexed_files}, "
            f"skipped_files={report.skipped_files}, "
            f"deleted_files={report.deleted_files}, "
            f"chunks={report.chunks}",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001 — degraded-режим важнее типа ошибки
        print(f"[startup] Ошибка индексации, degraded-режим: {exc}", flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Синхронно до приёма запросов: run_in_executor не блокирует event loop,
    # но uvicorn не начнёт принимать соединения до завершения startup.
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, index_at_startup)
    # Выбранный вариант поиска — в stdout для диагностики переключения
    # (ADR-015): env SEARCH_MODE, дефолт crag.
    try:
        print(f"SEARCH_MODE={search_mode()}", flush=True)
    except Exception as exc:  # noqa: BLE001 — диагностика не валит старт
        print(f"[startup] Не удалось определить SEARCH_MODE: {exc}", flush=True)
    yield


app = FastAPI(
    title="docs-qa-system API",
    description="Локальная RAG-система: Qdrant + Ollama (ADR-001..ADR-009)",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router, prefix="/api")
# Контрактный POST /ask (text/plain, ТЗ/ADR-012): без префикса /api, nginx
# этот путь не маршрутизирует — запрос идёт напрямую в backend :8000 (ADR-004).
app.include_router(plain_router)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Страховка: ни один сценарий не отдаёт клиенту 500 с трейсбеком.

    Ожидаемые ошибки (422/501/502/503) обрабатываются в routes.py; сюда
    попадает только действительно непредвиденное. Трейсбек уходит в лог,
    клиент получает нейтральный JSON.
    """
    import traceback

    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )
