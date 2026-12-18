"""HTTP API backend (Шаг 6: API).

Маршруты вынесены в `routes.py`; здесь — сборка приложения FastAPI:
JSON-API под префиксом `/api`, контрактный `POST /ask` (text/plain,
ТЗ/ADR-012) в корне приложения, и глобальный обработчик ошибок: любые
непойманные исключения превращаются в JSON 500 без трейсбека в теле
ответа (но логируются).
"""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from routes import plain_router, router

app = FastAPI(
    title="docs-qa-system API",
    description="Локальная RAG-система: Qdrant + Ollama (ADR-001..ADR-009)",
    version="1.0.0",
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
