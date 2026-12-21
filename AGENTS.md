# AGENTS.md

Инструкция для ИИ-агентов при работе с репозиторием `docs-qa-system`.

## О проекте
Локальная RAG-система (Question Answering) по корпусу Markdown-документов (`docs/` — корпус ТЗ `project_rag_search`). Система парсит MD-файлы, строит векторные эмбеддинги через локальный Ollama, сохраняет их в Qdrant и отвечает на вопросы по HTTP (`POST /ask`) и через веб-интерфейс. Качество поиска улучшается экспериментами и измеряется командой `eval/` (см. ТЗ).

## Технологический стек и инфраструктура
- **Backend:** Python, FastAPI, Requests (`Dockerfile.backend`)
- **Frontend:** JavaScript, React, сборка Vite (`Dockerfile.frontend` в `frontend/`, ADR-010); фронт — dev-инструмент, обязательный контракт — API `/ask` (ADR-012)
- **Vector DB:** Qdrant в отдельном Docker-контейнере (`qdrant:6333`)
- **LLM / Embeddings:** Ollama, запущенная на хост-машине вне Docker (`host.docker.internal:11434`). Генерация ответов — через OpenAI-совместимый API по env `LLM_BASE_URL`/`LLM_MODEL` (по умолчанию `qwen3:8b`, ADR-011). Модель эмбеддингов задаётся в `backend/config.yaml` (`ollama.model`), размерность вектора — `qdrant.vector_size` из того же конфига; метрика расстояния в Qdrant: `Cosine`.
- **Reverse Proxy:** Nginx (`nginx.conf`) — маршрутизирует `/` на frontend и `/api` на backend. Контрактный `POST /ask` (text/plain) идёт напрямую в backend на `:8000`, минуя nginx (ADR-012, ADR-004 не меняется)
- **Оркестрация:** Docker Compose (`docker-compose.yml`)

## Структура репозитория
- `backend/` — FastAPI-приложение (`main.py`, `routes.py`, `settings.py`, `models/`, `config.yaml`, `Dockerfile.backend`, `requirements.txt`, `requirements-dev.txt`); контекст сборки backend (ADR-007)
- `backend/parser/` — разбиение MD-файлов на чанки (`chunker.py`) и извлечение метаданных (`metadata.py`)
- `backend/vector_db/` — логика работы с векторным хранилищем (`indexer.py`)
- `frontend/` — клиентское приложение на React, сборка Vite (`src/` → `main.jsx`, `App.jsx`, `App.css`, `api.js`; `index.html`, `vite.config.js`, `package.json`, `package-lock.json`, `nginx.conf`, `Dockerfile.frontend`; ADR-010)
- `.env.example` — переменные docker-compose (ADR-009, ADR-011); `.env` не коммитится
- `.ai/adr/` — архитектурные решения (ADR-001 — ADR-017, `architecture.md`)
- `DECISIONS.md` — сводный реестр архитектурных, технических и продуктовых решений
- Локальные данные (не коммитятся): `docs/` (корпус), `questions.jsonl` (вопросы ТЗ), `logs/` (журнал запросов `logs/queries.jsonl`, ADR-012), `test/`, `todo/`, `eval/` (команда проверки из ТЗ)

## Жёсткие архитектурные ограничения (из ADR)
При написании кода и изменении конфигурации **строго запрещено** нарушать следующие правила:

1. **Никаких облачных сервисов (ADR-001):** запрещено подключать внешние API (OpenAI, Anthropic, Pinecone, Weaviate, облачные хранилища и т.д.) в состав системы. Система работает полностью офлайн на локальных ресурсах. (Облачная модель допустима только для личной отладки по ТЗ; все замеры и проверка — на локальной `qwen3:8b`.)
2. **Только Qdrant (ADR-002):** не заменять Qdrant на FAISS, Chroma или pgVector. Схема payload в Qdrant должна содержать поля `content` и `metadata`; при переходе на Named Vectors (например, BGE-M3) вектор хранится в Qdrant отдельно от payload (примечание в ADR-002).
3. **Ollama только на хосте (ADR-003):** не добавлять контейнер с Ollama в `docker-compose.yml`. Подключение из контейнера `backend` — через `host.docker.internal:11434` (на Linux — `extra_hosts: ["host.docker.internal:host-gateway"]`, `OLLAMA_HOST=0.0.0.0`).
4. **Поток данных через Backend (ADR-005):** парсер не пишет в Qdrant напрямую. Каноничный пайплайн: `Парсер → Backend → Ollama (эмбеддинги) → Backend → Qdrant`.
5. **Инкрементальная индексация:** обновления документов должны обрабатываться инкрементально, без полной пересборки коллекции в Qdrant. Индексация запускается автоматически при старте backend (ADR-013); `POST /api/index` остаётся доступным.
6. **Read-only доступ к документам (ADR-006, заменён ADR-008):** директория с документами на хосте монтируется в контейнер `backend` как `/data/docs` строго в режиме `read-only` (`:ro`): `${MD_HOST_PATH:-./docs}:/data/docs:ro` (корпус ТЗ — `./docs`). Запрещено писать или модифицировать файлы в `/data/docs` из кода.
7. **Граница env и config.yaml (ADR-005, ADR-009, ADR-011, ADR-015):** env обязателен для `LLM_BASE_URL` и `LLM_MODEL` (адрес и имя модели генерации; проверяющие подставляют свой адрес, приоритет env > `config.yaml`; дефолт в compose — `http://host.docker.internal:11434/v1` и `qwen3:8b`); `SEARCH_MODE` — вариант поиска (`crag` дефолт / `dense` / `hybrid`, ADR-015). В `backend/config.yaml` — модель эмбеддингов (`ollama.model`), размерность (`qdrant.vector_size`), пути контейнера (`/data/docs`, `qdrant:6333`, `host.docker.internal:11434`) и остальные параметры подключения. Имя модели генерации не хардкодить в `.py` файлах — только env/`config.yaml`.
8. **Модель эмбеддингов (ADR-011):** для векторизации в Ollama (`/api/embeddings` или `/api/embed`) используется модель из `backend/config.yaml` (`ollama.model`), без хардкода имени в `.py` файлах. Модель может меняться в экспериментах (целевой кандидат — BGE-M3, русскоязычная); размерность вектора всегда берётся из `qdrant.vector_size` конфига.
9. **Frontend только через `/api` (ADR-010):** фронтенд обращается к backend исключительно по относительному пути `/api/*` (same-origin через nginx). Запрещено хардкодить хост/порт backend в коде фронтенда, добавлять CORS в backend и обращаться из фронтенда напрямую к Qdrant (`qdrant:6333`) или Ollama (`host.docker.internal:11434`). Ответ LLM рендерится как plain text; `dangerouslySetInnerHTML` запрещён.
10. **Контракт `/ask` по ТЗ (ADR-012):** `POST http://localhost:8000/ask` — тело и ответ `text/plain` (не JSON), на ответ до 5 минут; при отсутствии ответа в базе — «В документах нет ответа». Параллельный JSON-эндпоинт `/api/ask` — для фронтенда. Каждый вопрос дописывается в журнал `logs/queries.jsonl`; источники в ответе — пути относительно `docs/`. nginx-маршрутизация (ADR-004) не меняется.
11. **Данные экспериментов (ТЗ):** каталог `eval/` — read-only: запрещено изменять его содержимое (включая `eval/run.py`, `eval/proxy.py`); ответы на вопросы не зашивать в код или промпты — они берутся только из проиндексированных `docs/`. Каталоги `docs/`, `questions.jsonl`, `logs/`, `test/`, `todo/`, `eval/` в git не коммитятся (см. `.gitignore`).

## Команды разработки и запуска
- Проверка конфига Compose: `docker-compose config`
- Запуск всей системы (строго в фоне `-d`): `docker-compose up -d --build`
- Просмотр последних логов (БЕЗ флага `-f`!): `docker-compose logs --tail=50 backend`
- Переключение варианта поиска (ADR-015): задать `SEARCH_MODE=crag|dense|hybrid` в `.env`, затем `docker-compose up -d` (без `--build` — пересоздание контейнера, образ не пересобирается); текущий режим — `GET /api/health` (поле `search_mode`) или лог backend при старте
- Проверка HTTP в Windows PowerShell (использовать `curl.exe`, а не `curl`): `curl.exe -I http://localhost:8080`
- Фронтенд (dev-сервер, ADR-010): `cd frontend && npm install && npm run dev` → http://localhost:5173 (`/api` проксируется на `http://localhost:8000`, нужен запущенный backend). Порт `3000` — это контейнер `frontend`, порт `8080` — корневой nginx.
- Сборка фронтенда локально: `cd frontend && npm run build` (результат в `frontend/dist/`, в Docker копируется в образ `nginx:alpine`)
- Тесты парсера (из корня репозитория): `python -m pytest backend/tests/parser -v`
- Dev-зависимости для тестов на хосте (prod-зависимости + pytest, httpx): `pip install -r backend/requirements-dev.txt`; полный набор тестов: `python -m pytest backend/tests -v`
- Замеры качества поиска (см. ТЗ; нужна Ollama с моделью генерации из `LLM_MODEL`):
  - Бейзлайн-агент на grep: `python eval/run.py --baseline`
  - Собственный вариант поиска: счётчик токенов `python eval/proxy.py` (отдельным процессом), запуск приложения с `LLM_BASE_URL=http://host.docker.internal:11500/v1`, затем `python eval/run.py --name <variant>`
  - После изменений поиска запускайте eval через skill `.opencode/skill/eval` и сравнивайте с прошлым результатом: `python scripts/compare_eval.py <старый.json> <новый.json>` (дельты summary, построчные дельты, деградации)
- Линтер (конфиг в `pyproject.toml`, CI — `.github/workflows/ci.yml`): `ruff check backend/`
- Автотестов фронтенда нет — проверка ручная (ADR-010).

## Правила работы агента
- Перед внесением архитектурных изменений сверяться с `DECISIONS.md` и файлами в `.ai/adr/`.
- Все ADR-001 — ADR-017 находятся в статусе «Принято» (ADR-006 заменён ADR-008; ADR-009 дополнен ADR-011).
- Не менять маршрутизацию в `nginx.conf` (`/` → frontend, `/api` → backend) без обновления `ADR-004`; контрактный `POST /ask` в nginx не маршрутизируется (ADR-012).
- Следить за консистентностью расположения `config.yaml` (в ADR-005 зафиксирован путь `backend/config.yaml`).
- Замеры из `eval/` не редактировать вручную; варианты поиска сравнивать только через `python eval/run.py` (ТЗ: минимум 4 варианта, включая один неудачный).

## Definition of Done (перед завершением задачи)
1. Код не нарушает требования локальности и ограничения из ADR-001 — ADR-017.
2. Конфигурации, порты и пути монтирования (`${MD_HOST_PATH:-./docs}:/data/docs:ro`, `qdrant:6333`, `host.docker.internal:11434`, env `LLM_BASE_URL`/`LLM_MODEL`) не сломаны; порты публикуются только на `127.0.0.1` (ADR-003, ToDo-10).
3. При изменении архитектуры или добавлении новых компонентов создан или обновлён соответствующий ADR в `.ai/adr/` и запись в `DECISIONS.md`.
4. Backend-правки: `python -m pytest backend/tests -v` зелёные (после `pip install -r backend/requirements-dev.txt`).
5. Изменения, влияющие на качество поиска, подтверждены замером `python eval/run.py --name <variant>`; каталоги `docs/`, `questions.jsonl`, `logs/`, `test/`, `todo/`, `eval/` в коммит не входят.
