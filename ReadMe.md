---
# Docs QA System

## 0. Подготовка
Перед запуском подготовьте данные и LLM:
1. **Документы:** поместите `.md`-файлы в `./data/md` (путь по умолчанию). При необходимости переопределите путь через `MD_HOST_PATH` в `.env` (шаблон — `.env.example`, ADR-009). Контейнер `backend` монтирует их read-only как `/data/md:ro` (ADR-008).
2. **LLM (Ollama):** на хост-машине должна быть запущена Ollama, доступная из контейнеров как `host.docker.internal:11434` (ADR-003):
   - модель эмбеддингов `nomic-v1.5-f16:latest` (размерность `768`) — указана в `backend/config.yaml`, вытягивается Ollama автоматически при первом обращении;
   - модель генерации задаётся в `backend/config.yaml` (`ollama.llm_model`); при необходимости переопределяется переменной `OLLAMA_LLM_MODEL` в `.env` (ADR-009).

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
- [ADR-008] Путь к документам на хосте задаётся MD_HOST_PATH, монтирование в контейнер /data/md read-only (заменяет ADR-006)
- [ADR-010] Фронтенд — Vite + React, запросы только по относительному `/api`, статика в multistage-образе `node:20-alpine` → `nginx:alpine` на порту 3000

> **Внимание:** Все изменения в документации должны соответствовать ADR-001-ADR-010. Проверьте, что:
> - Нет ссылок на облачные сервисы
> - Используется Qdrant как единственное векторное хранилище
> - Ollama доступна через host.docker.internal
> - Индексация документов происходит инкрементально
> - Фронтенд не выполняет прямой доступ к Qdrant и Ollama и обращается к backend только по `/api`
> - Документы доступны только для чтения
> - Порты всех сервисов публикуются только на `127.0.0.1` (наружу — единая точка входа nginx:8080); доступ из LAN закрыт