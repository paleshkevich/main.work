# RAG-система ответов на вопросы по базе документов (ИПК)

Локальная (полностью офлайн, ADR-001) RAG-система Question Answering по базе
знаний Института плоской космологии — корпус ТЗ `project_rag_search`. Пайплайн
ответа: **поиск релевантных чанков (вариант из `SEARCH_MODE`, по умолчанию
`crag`, ADR-015) → контекст в промпт → генерация qwen3:8b (Ollama) → ответ +
источники**. Документы индексируются автоматически при старте backend,
инкрементально (ADR-013).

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
   (volume `./logs`; каталог `logs/` уже есть в репозитории — `.gitkeep`).

## Настройка Ollama

```bash
ollama pull qwen3:8b                # модель генерации (дефолт LLM_MODEL)
ollama pull bge-m3:latest            # модель эмбеддингов (backend/config.yaml, 1024d)

# контекст 16k по ТЗ — задать до старта Ollama:
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

- **Windows (PowerShell):** `setx OLLAMA_CONTEXT_LENGTH 16384` и перезапустить
  Ollama — переменная читается при старте сервиса.
- **Linux:** запустить Ollama с `OLLAMA_HOST=0.0.0.0`, чтобы контейнеры её
  видели (`extra_hosts: ["host.docker.internal:host-gateway"]` уже добавлен в
  docker-compose.yml).
- **Смена модели эмбеддингов** — в `backend/config.yaml` (`ollama.model`,
  `qdrant.vector_size`); при смене `vector_size` `ensure_collection` делает
  drop/create коллекции, стартовая автоиндексация (ADR-013) пересобираёт
  корпус. Предыдущий вариант — `nomic-v1.5-f16:latest` (768d).

## Вариант поиска (SEARCH_MODE)

Активный вариант поиска переключается переменной окружения `SEARCH_MODE`
(ADR-015) — без пересборки образа backend:

| `SEARCH_MODE` | Реализация | Состав |
|---|---|---|
| `crag` (дефолт: env не задан/пуст) | `retrieval.crag.search` | dense round-1; при score top-1 < 0.75 — round-2 = `dense.search` (Cosine, единая шкала `Found.score`): LLM `expand_query` для длинных, пул `crag.top_k=12` для коротких; в промпт — `crag.context_chunks=12` чанков (`found` усекается до него). `fusion.fuse` в crag не используется (только `SEARCH_MODE=hybrid`, ADR-016) |
| `dense` | `retrieval.dense.search` | rewrite длинных (>2000 символов) + dense top-8 |
| `hybrid` | `retrieval.fusion.fuse` | rewrite длинных + dense top-50 + BM25 (Qdrant TEXT index по `content`) + RRF, top-8 |

Переключение: изменить `SEARCH_MODE` в `.env` и выполнить
`docker-compose up -d` (**без** `--build` — пересоздание контейнера, образ не
пересобирается). Неизвестное значение валит старт backend с понятной ошибкой
(`ConfigError`). Текущий режим видно в `GET /api/health` (поле `search_mode`)
и в логе backend при старте (`SEARCH_MODE=...`). По замерам ТЗ лучший —
`crag` (100/78 после ToDo-23/24), `dense`/`hybrid` оставлены как опции
(см. `REPORT.md`). Длинные вопросы с вложением (CSV/JSON/бинарный хвост)
сжимаются до LLM-вызовов: `condense_question` + бюджеты
`rewrite.question_max_chars` / `llm.max_prompt_chars` (ADR-017, ToDo-23);
`400 exceed_context_size` → повтор с более сильным сжатием, после исчерпания
— 413.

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
| `SEARCH_MODE` | `crag` | вариант поиска: `crag` \| `dense` \| `hybrid` (ADR-015, переключение без `--build`) |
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

Система следует ADR-001…ADR-017 (`.ai/adr/`, сводка в `DECISIONS.md`): локальная
работа без облачных сервисов (ADR-001), Qdrant как единственное векторное
хранилище (ADR-002), Ollama на хосте через `host.docker.internal` (ADR-003),
nginx: `/` → frontend, `/api` → backend (ADR-004), поток данных через backend
(ADR-005), документы read-only (ADR-008), env-граница `LLM_BASE_URL`/`LLM_MODEL`
(ADR-011), контракт `POST /ask` и журнал (ADR-012), автозапуск индексации
(ADR-013), фронтенд только через `/api` (ADR-010), вариант поиска через env
`SEARCH_MODE` (ADR-015), каскад crag поверх hybrid — оба варианта не помогли,
тема закрыта (ADR-016), обработка длинных входов — `condense` + бюджеты
контекста (ADR-017).
