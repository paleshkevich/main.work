### Архитектура системы

#### Основные компоненты
1. **Парсер MD-файлов** — модуль backend (`backend/parser/`, ADR-007): разбивает документы на чанки и извлекает метаданные; в Qdrant напрямую не пишет, поток: Парсер → Backend → Ollama → Backend → Qdrant (ADR-005).
2. **Векторное хранилище (Qdrant)** — локальное хранение векторных эмбеддингов для быстрого поиска.
3. **Бэкенд (FastAPI)** — обрабатывает запросы, взаимодействует с Qdrant и Ollama. При старте (lifespan) автоматически индексирует `docs/` (ADR-013); принимает контрактный `POST /ask` (text/plain, ADR-012) и JSON `/api/ask` для фронтенда; каждый вопрос пишет в журнал `logs/queries.jsonl`.
4. **Фронтенд (React, Vite)** — веб-интерфейс для взаимодействия с системой; обращается к backend только по относительному `/api` (same-origin через nginx), в прод-образе статика раздаётся внутренним nginx на порту `3000` (ADR-010).
5. **Nginx** — reverse proxy для маршрутизации трафика между компонентами (`/` → frontend, `/api` → backend); контрактный `/ask` идёт напрямую в backend на `:8000`, минуя nginx (ADR-012).
6. **Ollama** — локальный сервис для генерации векторных эмбеддингов и ответов; генерация — через OpenAI-совместимый API по env `LLM_BASE_URL`/`LLM_MODEL` (ADR-011).

#### Технологический стек
- **Бэкенд**: Python, FastAPI, Requests
- **Фронтенд**: JavaScript, React, Vite (сборка в образе `nginx:alpine`, ADR-010)
- **Векторное хранилище**: Qdrant (Docker)
- **Эмбеддинги**: Ollama (локально), модель из `backend/config.yaml` (`ollama.model`, ADR-011)
- **LLM генерации**: Ollama (локально), `qwen3:8b` через `LLM_BASE_URL`/`LLM_MODEL` (ADR-011)
- **Деплой**: Docker, Docker Compose
- **Прокси**: Nginx

#### Схема архитектуры (Mermaid)
```mermaid
graph TD
    U[Пользователь / проверка ТЗ] -->|POST /ask, text/plain, :8000| D
    A[Пользователь] --> B[Фронтенд (React)]
    B --> C[Nginx]
    C -->|/api| D[Бэкенд (FastAPI)]
    S[Старт backend (lifespan)] -->|автоиндексация docs/| I[Инкрементальная индексация]
    D --> I
    I --> P[Парсер MD]
    I --> E[Ollama: эмбеддинги (ollama.model)]
    I --> Q[Qdrant]
    D -->|поиск| Q
    D -->|контекст → генерация, LLM_BASE_URL/v1| F[Ollama: qwen3:8b]
    D -->|журнал| L[(logs/queries.jsonl)]
    D -->|ответ + источники (пути от docs/)| U
```

#### Структура проекта
```
docs-qa-system/
├── backend/
│   ├── main.py
│   ├── routes.py
│   ├── settings.py
│   ├── config.yaml
│   ├── requirements.txt
│   ├── Dockerfile.backend
│   ├── models/
│   │   └── schemas.py
│   ├── parser/
│   │   ├── chunker.py
│   │   └── metadata.py
│   └── vector_db/
│       └── indexer.py
├── frontend/
│   ├── Dockerfile.frontend
│   ├── nginx.conf
│   ├── vite.config.js
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       ├── App.css
│       └── api.js
├── docker-compose.yml
├── nginx.conf
├── .env.example
├── .ai/adr/                 # ADR-001 — ADR-013, architecture.md
├── todo/                    # задачи (не коммитится)
├── docs/                    # корпус ТЗ (не коммитится, монтируется как /data/docs:ro)
├── logs/                    # журнал queries.jsonl (не коммитится, volume)
├── eval/                    # команда проверки ТЗ (не коммитится, read-only)
├── questions.jsonl          # вопросы ТЗ (не коммитится)
└── test/                    # локальные проверки (не коммитится)
```

#### Примечания
- Все компоненты развернуты локально, без облачных сервисов.
- Ollama работает как отдельный сервис на localhost; адрес и модель генерации — env `LLM_BASE_URL`/`LLM_MODEL` (ADR-011).
- Nginx обеспечивает безопасную маршрутизацию между фронтендом и бэкендом; `/ask` идёт напрямую в backend (ADR-012).
- Индексация документов происходит инкрементально и запускается автоматически при старте backend (ADR-013).
- Каждый вопрос дописывается в `logs/queries.jsonl` (ADR-012); источники в ответе — пути относительно `docs/`.
