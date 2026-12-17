---
# Docs QA System

## 0. Подготовка
Перед запуском подготовьте данные и LLM:
1. **Документы:** поместите корпус (`.md`-файлы) в `./docs` — это корпус ТЗ `project_rag_search`. Контейнер `backend` монтирует его read-only как `/data/docs:ro` (`./docs:/data/docs:ro`, ADR-008 в новой редакции). При необходимости переопределите путь на хосте через `MD_HOST_PATH` в `.env` (шаблон — `.env.example`, ADR-009/ADR-011).
2. **LLM (Ollama):** на хост-машине должна быть запущена Ollama, доступная из контейнеров как `host.docker.internal:11434` (ADR-003):
   - модель генерации задаётся переменными окружения `LLM_BASE_URL` и `LLM_MODEL` (по умолчанию `http://host.docker.internal:11434/v1` и `qwen3:8b`, ADR-011); проверяющие подставляют свой адрес;
   - модель эмбеддингов задаётся в `backend/config.yaml` (`ollama.model`, ADR-011 — может меняться в экспериментах, размерность берётся из `qdrant.vector_size`), вытягивается Ollama автоматически при первом обращении.
3. **Журнал:** на каждый вопрос backend дописывает строку в `logs/queries.jsonl` (volume, файл виден вне контейнера, ADR-012).
4. **Фронтенд** — dev-инструмент; обязательный контракт проверки — API `POST /ask` (text/plain, порт `8000`, ADR-012).

## 1. Запуск системы
1. Убедитесь, что Docker Desktop запущен
2. Выполните команду:
   ```bash
   docker-compose up -d --build
   ```
3. Дождитесь завершения сборки контейнеров

## 2. Проверка статуса
```bash
docker-compose ps
```
Ожидаемый результат: все контейнеры в состоянии `Up`

## 3. Просмотр логов
```bash
docker-compose logs --tail=50 backend
```
Проверьте, что нет ошибок в логах

## 4. Фронтенд
### 4.1. Режим разработки (Vite dev-server)
1. Убедитесь, что backend запущен и доступен на `http://localhost:8000`.
2. Перейдите в директорию frontend и установите зависимости:
   ```bash
   cd frontend
   npm install
   ```
3. Запустите dev-сервер:
   ```bash
   npm run dev
   ```
4. Откройте браузер по адресу http://localhost:5173 — запросы к `/api` проксируются на `http://localhost:8000` (ADR-010).
5. Сборка статики: `npm run build` (результат в `frontend/dist/`).

### 4.2. Через Docker
- http://localhost:8080 — через корневой nginx (`/` → frontend, `/api` → backend)
- http://localhost:3000 — напрямую на контейнер `frontend` (внутренний nginx со статикой); дублирует nginx:8080, используйте только для отладки

## 5. Проверка Nginx
```bash
curl.exe -I http://localhost:8080
```
Ожидаемый ответ: `200 OK`

## 6. Тесты
Тесты backend выполняются на хосте (вне Docker):
```bash
pip install -r backend/requirements-dev.txt
python -m pytest backend/tests -v
```
`requirements-dev.txt` включает prod-зависимости плюс `pytest` и `httpx` (нужен для `fastapi.testclient`). Тестов фронтенда нет — проверка ручная (ADR-010).

## Соблюдение ADR
- [ADR-001] Локальная работа без облачных сервисов
- [ADR-002] Используется Qdrant как векторное хранилище
- [ADR-003] Ollama запущен на хосте через host.docker.internal
- [ADR-004] Nginx как reverse-proxy: `/` → frontend, `/api` → backend
- [ADR-005] Поток данных через Backend
- [ADR-009] `.env` только для docker-compose-переменных и `OLLAMA_LLM_MODEL`; подключения и модели — в `backend/config.yaml`
- [ADR-007] Каталоги `parser/` и `vector_db/` перенесены в `backend/`, контекст сборки backend — `./backend`
- [ADR-008] Путь к документам на хосте задаётся MD_HOST_PATH (по умолчанию `./docs` — корпус ТЗ), монтирование в контейнер `/data/docs` read-only (заменяет ADR-006)
- [ADR-011] Модель генерации — env `LLM_BASE_URL`/`LLM_MODEL` (приоритет env > config); модель эмбеддингов и пути контейнера — в `backend/config.yaml`
- [ADR-012] Контракт ТЗ: `POST /ask` (text/plain, :8000), журнал `logs/queries.jsonl`, источники — пути относительно `docs/`
- [ADR-013] Автозапуск индексации при старте backend (lifespan), инкрементально; `POST /api/index` остаётся
- [ADR-010] Фронтенд — Vite + React, запросы только по относительному `/api`, статика в multistage-образе `node:20-alpine` → `nginx:alpine` на порту 3000

> **Внимание:** Все изменения в документации должны соответствовать ADR-001-ADR-013. Проверьте, что:
> - Нет ссылок на облачные сервисы
> - Используется Qdrant как единственное векторное хранилище
> - Ollama доступна через host.docker.internal; модель генерации — через `LLM_BASE_URL`/`LLM_MODEL` (ADR-011)
> - Индексация документов происходит инкрементально и запускается автоматически при старте (ADR-013)
> - Фронтенд не выполняет прямой доступ к Qdrant и Ollama и обращается к backend только по `/api`
> - Документы доступны только для чтения (`./docs:/data/docs:ro`)
> - Порты всех сервисов публикуются только на `127.0.0.1` (наружу — единая точка входа nginx:8080); доступ из LAN закрыт