# RAG-система ответов на вопросы по базе документов (ИПК)

Локальная (полностью офлайн, ADR-001) RAG-система Question Answering по базе
знаний Института плоской космологии — корпус ТЗ `project_rag_search`. Пайплайн
ответа: **поиск релевантных чанков (dense, Qdrant) → контекст в промпт →
генерация qwen3:8b (Ollama) → ответ + источники**. Документы индексируются
автоматически при старте backend, инкрементально (ADR-013).

Документация: архитектура — [ARCHITECTURE.md](ARCHITECTURE.md), сводный реестр
решений — [DECISIONS.md](DECISIONS.md), ADR — `.ai/adr/`.

## Требования

- **Docker Desktop** (с Compose).
- **Ollama на хост-машине** (вне Docker, ADR-003): контейнеры обращаются к ней
  по `host.docker.internal:11434`. Ориентир по железу: GPU с 12 ГБ VRAM —
  комфортная скорость генерации; 8 ГБ — работает, но медленнее.
- **Python 3.10+** на хосте — только для тестов и eval; само приложение живёт
  в Docker.

## Подготовка данных (до запуска)

Материалы задания кладутся в корень проекта руками — это локальные материалы,
в git они не входят.

1. **База знаний**: создайте в корне папку `docs/` и положите туда файлы базы
   знаний из комплекта задания (поддерживаются форматы `md`, `txt`, `csv`,
   `json`, `yaml`). Папка монтируется в контейнер backend read-only
   (`${MD_HOST_PATH:-./docs}:/data/docs:ro`, ADR-008) и индексируется
   автоматически при старте backend (ADR-013, до 10 минут на первый прогон).
2. **Вопросы и eval** (для прогонов проверки): `questions.jsonl` — в корень
   проекта, каталог `eval/` — рядом (команда проверки из ТЗ, read-only).
3. **Журнал**: `logs/queries.jsonl` создаётся backend автоматически
   (volume `./logs`).

## Настройка Ollama

```bash
ollama pull qwen3:8b                # модель генерации (дефолт LLM_MODEL)
ollama pull nomic-v1.5-f16:latest   # модель эмбеддингов (backend/config.yaml, 768; до перехода на BGE-M3)

# контекст 16k по ТЗ — задать до старта Ollama:
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

- **Windows (PowerShell):** `setx OLLAMA_CONTEXT_LENGTH 16384` и перезапустить
  Ollama — переменная читается при старте сервиса.
- **Linux:** запустить Ollama с `OLLAMA_HOST=0.0.0.0`, чтобы контейнеры её
  видели (`extra_hosts: ["host.docker.internal:host-gateway"]` уже добавлен в
  docker-compose.yml).

## Запуск

```bash
docker-compose up -d --build
docker-compose logs --tail=50 backend   # дождаться индексации (до 10 минут при первом старте)
```

Проверка контракта ТЗ — `POST /ask`: тело и ответ `text/plain` (не JSON), порт
`8000`, до 5 минут на ответ (ADR-012). В Windows PowerShell — `curl.exe`:

```bash
curl.exe -X POST http://localhost:8000/ask -H "Content-Type: text/plain" --data "Кто основал Институт плоской космологии?"
```

Ответ содержит текст и блок «Источники:» (пути относительно `docs/`); если
ответа в базе нет — дословно «В документах нет ответа» без источников.

Веб-интерфейс — dev-инструмент (обязательный контракт проверки — API):
http://localhost:8080 — единая точка входа nginx (`/` → frontend,
`/api` → backend; вопросы уходят через `/api/ask`).

Все порты публикуются только на `127.0.0.1`: `8000` backend, `8080` nginx,
`3000` frontend, `6333` Qdrant.

## Примеры вопросов

| Вопрос | Ожидаемое в ответе |
|---|---|
| Кто основал Институт плоской космологии? | Аркадий Никанорович Квадратов; устав утверждён 12 марта 1889 года |
| Какое актуальное значение постоянной Разбегания? | H₂ = 64,9 ± 1,3 (проект ТОНКИЙ ЛУЧ, 2016–2019) |
| Как зовут кошку с обсерватории «Касательная»? | Абсцисса (журнал наблюдений «Касательная», 2023) |
| Когда была открыта Туманность Штрих? | 2 октября 1897 года |
| Кто написал роман «Война и мир»? | «В документах нет ответа» — отказ-вопрос: темы нет в базе |

## Переменные окружения

Шаблон — `.env.example` (скопировать в `.env`; `.env` не коммитится, ADR-009).

| Переменная | Дефолт | Назначение |
|---|---|---|
| `LLM_BASE_URL` | `http://host.docker.internal:11434/v1` | адрес OpenAI-совместимого API генерации (приоритет env > `backend/config.yaml`, ADR-011) |
| `LLM_MODEL` | `qwen3:8b` | имя модели генерации |
| `MD_HOST_PATH` | `./docs` | папка с документами на хосте (монтируется read-only как `/data/docs`) |
| `NGINX_PORT` / `BACKEND_PORT` / `FRONTEND_PORT` / `QDRANT_PORT` | `8080` / `8000` / `3000` / `6333` | публикуемые порты (только `127.0.0.1`) |

Модель эмбеддингов и пути внутри контейнера в env не выносятся — они задаются
только в `backend/config.yaml` (`ollama.model`, `qdrant.vector_size`,
`/data/docs`, `qdrant:6333`, `host.docker.internal:11434`, ADR-011).

## Журнал и результаты

- **Журнал запросов**: `logs/queries.jsonl` — на каждый вопрос дописывается
  JSON-строка `{question, queries, found, answer}` (ADR-012); `found[*].file` —
  путь относительно `docs/`. Журнал читает eval.
- **Результаты замеров**: `eval_results/<дата>_<вариант>.json` — по ТЗ
  коммитятся в git.

## Оценка качества (eval)

Качество поиска и ответов измеряется командой `eval/` (read-only) по вопросам
из `questions.jsonl`: доля верных ответов, качество поиска, время, токены.
Нужна запущенная Ollama с моделью генерации из `LLM_MODEL`:

```bash
python eval/proxy.py                     # счётчик токенов, порт 11500 -> Ollama
python eval/run.py --name <вариант>      # прогон приложения, результат в eval_results/
python eval/run.py --baseline            # бейзлайн-агент на grep
python scripts/compare_eval.py <старый.json> <новый.json>   # сравнение прогонов
```

Подробная инструкция — `.opencode/skill/eval/SKILL.md`.

## Тесты и линтер

```bash
pip install -r backend/requirements-dev.txt   # prod-зависимости + pytest, httpx
python -m pytest backend/tests -v             # тесты backend (на хосте, вне Docker)
ruff check backend/                           # линтер (конфиг в pyproject.toml)
```

CI (GitHub Actions, `.github/workflows/ci.yml`) на каждый push/PR запускает
`ruff check backend/` и `python -m pytest backend/tests -v`. Автотестов
фронтенда нет — проверка ручная (ADR-010).

## Соблюдение ADR

Система следует ADR-001…ADR-013 (`.ai/adr/`, сводка в `DECISIONS.md`): локальная
работа без облачных сервисов (ADR-001), Qdrant как единственное векторное
хранилище (ADR-002), Ollama на хосте через `host.docker.internal` (ADR-003),
nginx: `/` → frontend, `/api` → backend (ADR-004), поток данных через backend
(ADR-005), документы read-only (ADR-008), env-граница `LLM_BASE_URL`/`LLM_MODEL`
(ADR-011), контракт `POST /ask` и журнал (ADR-012), автозапуск индексации
(ADR-013), фронтенд только через `/api` (ADR-010).
