# AGENTS.md

Инструкция для ИИ-агентов при работе с репозиторием `docs-qa-system`.

## О проекте
Локальная RAG-система (Question Answering) по базе Markdown-документов. Система парсит MD-файлы, строит векторные эмбеддинги через локальный Ollama, сохраняет их в Qdrant и предоставляет веб-интерфейс для поиска и ответов на вопросы.

## Технологический стек и инфраструктура
- **Backend:** Python, FastAPI, Requests (`Dockerfile.backend`)
- **Frontend:** JavaScript, React, сборка Vite (`Dockerfile.frontend` в `frontend/`, ADR-010)
- **Vector DB:** Qdrant в отдельном Docker-контейнере (`qdrant:6333`)
- **LLM / Embeddings:** Ollama, запущенная на хост-машине вне Docker (`host.docker.internal:11434`). Модель для векторизации (embeddings): строго **`nomic-v1.5-f16:latest`** (размерность вектора: `768`, метрика расстояния в Qdrant: `Cosine`).
- **Reverse Proxy:** Nginx (`nginx.conf`) — маршрутизирует `/` на frontend и `/api` на backend
- **Оркестрация:** Docker Compose (`docker-compose.yml`)

## Структура репозитория
- `backend/` — FastAPI-приложение (`main.py`, `routes.py`, `settings.py`, `models/`, `config.yaml`, `Dockerfile.backend`, `requirements.txt`, `requirements-dev.txt`); контекст сборки backend (ADR-007)
- `backend/parser/` — разбиение MD-файлов на чанки (`chunker.py`) и извлечение метаданных (`metadata.py`)
- `backend/vector_db/` — логика работы с векторным хранилищем (`indexer.py`)
- `frontend/` — клиентское приложение на React, сборка Vite (`src/` → `main.jsx`, `App.jsx`, `App.css`, `api.js`; `index.html`, `vite.config.js`, `package.json`, `package-lock.json`, `nginx.conf`, `Dockerfile.frontend`; ADR-010)
- `.env.example` — переменные docker-compose (ADR-009); `.env` не коммитится
- `docs/ai/` — архитектурные решения (ADR-001 — ADR-010)
- `DECISIONS.md` — сводный реестр архитектурных, технических и продуктовых решений

## Жёсткие архитектурные ограничения (из ADR)
При написании кода и изменении конфигурации **строго запрещено** нарушать следующие правила:

1. **Никаких облачных сервисов (ADR-001):** запрещено подключать внешние API (OpenAI, Anthropic, Pinecone, Weaviate, облачные хранилища и т.д.). Система должна работать полностью офлайн на локальных ресурсах.
2. **Только Qdrant (ADR-002):** не заменять Qdrant на FAISS, Chroma или pgVector. Схема payload в Qdrant должна содержать поля: `content`, `metadata`, `embedding`.
3. **Ollama только на хосте (ADR-003):** не добавлять контейнер с Ollama в `docker-compose.yml`. Подключение из контейнера `backend` строго через `host.docker.internal:11434`.
4. **Поток данных через Backend (ADR-005):** парсер не пишет в Qdrant напрямую. Каноничный пайплайн: `Парсер → Backend → Ollama (эмбеддинги) → Backend → Qdrant`.
5. **Инкрементальная индексация:** обновления документов должны обрабатываться инкрементально, без полной пересборки коллекции в Qdrant.
6. **Read-only доступ к документам (ADR-006, заменён ADR-008):** директория с документами на хосте (путь задаётся `MD_HOST_PATH` в `.env`, по умолчанию `./data/md`) монтируется в контейнер `backend` как `/data/md` строго в режиме `read-only` (`:ro`): `${MD_HOST_PATH:-./data/md}:/data/md:ro`. Запрещено писать или модифицировать файлы в `/data/md` из кода.
7. **Конфигурация в YAML (ADR-005, ADR-009):** настройки подключений и моделей хранить в `backend/config.yaml`. `.env` используется только для переменных docker-compose (`MD_HOST_PATH`, порты) и переопределения `OLLAMA_LLM_MODEL` по ADR-009; имя модели эмбеддингов и пути контейнера (`/data/md`, `qdrant:6333`, `host.docker.internal:11434`) в `.env` не выносить.
8. **Модель эмбеддингов:** Для векторизации в Ollama (`/api/embeddings` или `/api/embed`) использовать строго модель **`nomic-v1.5-f16:latest`** (размерность `768`), заданную в `backend/config.yaml`, без хардкода имени модели в `.py` файлах.
9. **Frontend только через `/api` (ADR-010):** фронтенд обращается к backend исключительно по относительному пути `/api/*` (same-origin через nginx). Запрещено хардкодить хост/порт backend в коде фронтенда, добавлять CORS в backend и обращаться из фронтенда напрямую к Qdrant (`qdrant:6333`) или Ollama (`host.docker.internal:11434`). Ответ LLM рендерится как plain text; `dangerouslySetInnerHTML` запрещён.

## Команды разработки и запуска
- Проверка конфига Compose: `docker-compose config`
- Запуск всей системы (строго в фоне `-d`): `docker-compose up -d --build`
- Просмотр последних логов (БЕЗ флага `-f`!): `docker-compose logs --tail=50 backend`
- Проверка HTTP в Windows PowerShell (использовать `curl.exe`, а не `curl`): `curl.exe -I http://localhost:8080`
- Фронтенд (dev-сервер, ADR-010): `cd frontend && npm install && npm run dev` → http://localhost:5173 (`/api` проксируется на `http://localhost:8000`, нужен запущенный backend). Порт `3000` — это контейнер `frontend`, порт `8080` — корневой nginx.
- Сборка фронтенда локально: `cd frontend && npm run build` (результат в `frontend/dist/`, в Docker копируется в образ `nginx:alpine`)
- Тесты парсера (из корня репозитория): `python -m pytest backend/tests/parser -v`
- Dev-зависимости для тестов на хосте (prod-зависимости + pytest, httpx): `pip install -r backend/requirements-dev.txt`; полный набор тестов: `python -m pytest backend/tests -v`
- Автотестов фронтенда нет — проверка ручная (ADR-010).
- *(При добавлении тестов и линтеров — дописать сюда актуальные команды `pytest` / `ruff`)*

## Правила работы агента
- Перед внесением архитектурных изменений сверяться с `DECISIONS.md` и файлами в `docs/ai/`.
- Все ADR-001 — ADR-010 находятся в статусе «Принято» (ADR-006 заменён ADR-008).
- Не менять маршрутизацию в `nginx.conf` (`/` → frontend, `/api` → backend) без обновления `ADR-004`.
- Следить за консистентностью расположения `config.yaml` (в ADR-005 зафиксирован путь `backend/config.yaml`).

## Definition of Done (перед завершением задачи)
1. Код не нарушает требования локальности и ограничения из ADR-001 — ADR-010.
2. Конфигурации, порты и пути монтирования (`${MD_HOST_PATH:-./data/md}:/data/md:ro`, `qdrant:6333`, `host.docker.internal:11434`) не сломаны; порты публикуются только на `127.0.0.1` (ADR-003, ToDo-10).
3. При изменении архитектуры или добавлении новых компонентов создан или обновлён соответствующий ADR в `docs/ai/` и запись в `DECISIONS.md`.
4. Backend-правки: `python -m pytest backend/tests -v` зелёные (после `pip install -r backend/requirements-dev.txt`).
