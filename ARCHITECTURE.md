# Архитектура (одна страница)

Локальная RAG-система ответов на вопросы по базе документов. Полностью офлайн
(ADR-001): Qdrant для векторов, Ollama на хост-машине для эмбеддингов и
генерации. Свободные решения — `.ai/adr/` (ADR-001…ADR-016), сводка —
`DECISIONS.md`.

## Путь вопроса до ответа

```mermaid
flowchart LR
    Q[Вопрос<br/>POST /ask, text/plain] --> B[Backend :8000]
    B --> R["retrieval.search<br/>SEARCH_MODE: crag (дефолт) / dense / hybrid"]
    R -- эмбеддинг запроса --> O[Ollama на хосте<br/>host.docker.internal:11434]
    O --> R
    R -- dense (crag/dense)<br/>dense+BM25 (hybrid) --> QD[(Qdrant<br/>qdrant:6333)]
    R -- контекст чанков --> P[Промпт + qwen3:8b<br/>LLM_BASE_URL/v1]
    P --> O
    P -- ответ + источники --> A[Ответ text/plain<br/>или «В документах нет ответа»]
    B -- JSON-строка --> L[(logs/queries.jsonl)]
```

1. **`POST /ask`** — контракт ТЗ (ADR-012): тело и ответ `text/plain`, порт
   `8000` напрямую в backend (nginx этот путь не маршрутизирует, ADR-004).
   Параллельный JSON-эндпоинт `POST /api/ask` — для фронтенда.
2. **Поиск** — единый слой `backend/retrieval/`, вариант выбирается env
   `SEARCH_MODE` (ADR-015), дефолт `crag`:
   - **crag** (по умолчанию): dense round-1; при score top-1 < 0.75 —
     round-2 = `dense.search` (Cosine, единая шкала `Found.score`):
     длинный запрос LLM расширяет синонимами `expand_query`, короткий
     ищется с `crag.top_k=12`; в промпт — `crag.context_chunks=12` чанков
     (`found` усекается до него). `fusion.fuse` в crag не используется
     (только `SEARCH_MODE=hybrid`, ADR-016); тема каскада crag+hybrid
     закрыта — ToDo-18 (round2=fusion) роста не дал, ToDo-19 вернул
     round2=dense, ToDo-20 откалибровал `top_k=12`, ToDo-21/A задал
     `context_chunks: 12` (96/74/8.4/4024);
   - **dense**: rewrite длинных запросов (>2000 символов) + dense top-8;
   - **hybrid**: rewrite длинных + dense top-50 + BM25 (Qdrant payload TEXT
     index по `content`) + RRF-слияние (серверный Fusion.RRF), top-8.
   **Длинные входы** (ToDo-23, ADR-017): перед поиском и LLM-вызовами вопрос
   сжимается format-agnostic `condense_question` до
   `rewrite.question_max_chars` (1500 символов; оставляются абзацы с
   признаками вопроса — CSV/JSON/бинарный хвост отсекается); промпт генерации
   ограничен `llm.max_prompt_chars` (16000, дальние чанки отбрасываются);
   на `400 exceed_context_size` — повтор с более сильным сжатием (после
   исчерпания — 413). `question` в журнале — полный исходник, `queries` —
   сжатые запросы.
   Эмбеддинг вопроса — Ollama (модель из `backend/config.yaml`) → Qdrant
   (косинус, размерность `qdrant.vector_size`, payload `content` + `metadata`,
   ADR-002). Режимы подменяются в этом же слое без правок маршрутов.
3. **Генерация** — OpenAI-совместимый `chat/completions` на
   `{LLM_BASE_URL}/chat/completions`, модель `LLM_MODEL` (дефолт `qwen3:8b`,
   ADR-011). Ответ опирается только на контекст; отказ модели нормализуется к
   фразе ТЗ «В документах нет ответа» (без блока источников).
4. **Источники** — пути относительно `docs/` из `metadata.path` точек Qdrant.
5. **Журнал** — каждый вопрос дописывается в `logs/queries.jsonl`:
   `{question, queries, found, answer}` (читает eval).

На ответ до 5 минут (таймаут LLM 300 с; nginx-таймауты выше). Ошибки сервисов —
HTTP 502/503, всё в `text/plain` для `/ask`; слишком длинный вход после
исчерпания сжатия — HTTP 413.

## Индексация при старте

`docker compose up` → lifespan backend (ADR-013) → инкрементальный индексатор
`backend/vector_db/indexer.py`: парсер чанков → эмбеддинги (Ollama) → upsert в
Qdrant (каноничный поток данных: парсер не пишет в Qdrant напрямую, ADR-005).
Инкрементальность — по `sha256` файла: снапшот коллекции одним scroll,
совпал — skip, изменился — delete + upsert, пропал — delete. uvicorn принимает
запросы только после завершения индексации; сбой — degraded-режим. Ручной
дозапуск — `POST /api/index` (503 при параллельном). Каталог `docs/`
монтируется read-only (`:ro`, ADR-008).

## Контейнеры и процессы

| Компонент | Где | Порт | Назначение |
|---|---|---|---|
| `qdrant` | контейнер | `127.0.0.1:6333` | векторное хранилище, volume `qdrant_data` |
| `backend` | контейнер | `127.0.0.1:8000` | FastAPI: индексация, `/ask`, `/api/*`, журнал |
| `frontend` | контейнер | `127.0.0.1:3000` | React/Vite статика в `nginx:alpine` (dev-инструмент, ADR-010) |
| `nginx` | контейнер | `127.0.0.1:8080` | `/` → frontend, `/api` → backend (ADR-004) |
| Ollama | хост-машина | `11434` | эмбеддинги + генерация; адрес через `host.docker.internal` (ADR-003) |

Фронтенд обращается к backend только по относительному `/api` через nginx,
без прямого доступа к Qdrant/Ollama.

## Форматы и стратегии чанкования

`backend/parser/chunker.py` — диспетчер по расширению (лимит чанка 2400
символов, чанк = `{content, header, chunk_idx}`):

- **`.md`** — секции по заголовкам `#`…`######` (fenced-блоки не считаются
  заголовками), длинные секции режутся по абзацам и предложениям; `header` —
  текст последнего заголовка;
- **`.txt`** — секции по строкам `[Название]` и абзацам;
- **`.csv`** — комментарии-`#` и заголовок колонок повторяются в каждом чанке;
- **`.json`, `.yaml/.yml`** — рекурсивный обход узлов (ошибка парсинга —
  деградация до txt-стратегии).

Payload точки: `content` + `metadata {path, header, chunk_idx, file_hash}`.
