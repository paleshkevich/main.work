### Архитектура системы

#### Основные компоненты
1. **Парсер MD-файлов** — модуль backend (`backend/parser/`, ADR-007): разбивает документы на чанки и извлекает метаданные; в Qdrant напрямую не пишет, поток: Парсер → Backend → Ollama → Backend → Qdrant (ADR-005).
2. **Векторное хранилище (Qdrant)** — локальное хранение векторных эмбеддингов для быстрого поиска.
3. **Бэкенд (FastAPI)** — обрабатывает запросы, взаимодействует с Qdrant и Ollama.
4. **Фронтенд (React, Vite)** — веб-интерфейс для взаимодействия с системой; обращается к backend только по относительному `/api` (same-origin через nginx), в прод-образе статика раздаётся внутренним nginx на порту `3000` (ADR-010).
5. **Nginx** — reverse proxy для маршрутизации трафика между компонентами.
6. **Ollama** — локальный сервис для генерации векторных эмбеддингов и ответов.

#### Технологический стек
- **Бэкенд**: Python, FastAPI, Requests
- **Фронтенд**: JavaScript, React, Vite (сборка в образе `nginx:alpine`, ADR-010)
- **Векторное хранилище**: Qdrant (Docker)
- **Эмбеддинги**: Ollama (локально)
- **Деплой**: Docker, Docker Compose
- **Прокси**: Nginx

#### Схема архитектуры (Mermaid)
```mermaid
graph TD
    A[Пользователь] --> B[Фронтенд (React)]
    B --> C[Nginx]
    C --> D[Бэкенд (FastAPI)]
    D --> E[Qdrant]
    D --> F[Ollama]
    D --> G[Парсер MD]
    D --> H[Инкрементальная индексация]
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
└── docs/ai/
    ├── ADR-001-запрет-на-облачные-сервисы.md
    ├── ADR-002-использование-qdrant.md
    ├── ADR-003-структура-docker-контейнеров.md
    ├── ADR-004-использование-nginx.md
    ├── ADR-005-взаимодействие-компонентов-и-конфигурации.md
    ├── ADR-006-монтирование-директории-с-md-файлами-в-контейнер-backend.md
    ├── ADR-007-перенос-parser-и-vector_db-в-backend.md
    ├── ADR-008-монтирование-data-md-через-переменную-окружения.md
    ├── ADR-009-env-файлы-и-переменные-окружения.md
    └── ADR-010-frontend-стек-и-раздача-статики.md
```

#### Примечания
- Все компоненты развернуты локально, без облачных сервисов.
- Ollama работает как отдельный сервис на localhost.
- Nginx обеспечивает безопасную маршрутизацию между фронтендом, бэкендом и Ollama.
- Инкрементальная индексация позволяет обновлять данные без пересборки всей базы.