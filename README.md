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
- **Python 3.10+** на хосте — только для тестов, eval и скачивания модели
  реранкера (`huggingface_hub`); само приложение живёт в Docker.
- **Опционально, для варианта rerank**: `huggingface_hub` (`pip install
  huggingface_hub`) и ~600 МБ на диске под модель `bge-m3-reranker` (int8).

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

## Модель реранкера (cross-encoder, опционально)

Вариант поиска `rerank` (ToDo-13/06) использует cross-encoder
`bge-reranker-v2-m3` через ONNX Runtime в контейнере backend (настоящий
cross-encoder: пара `(query, chunk)` → скалярный скор; Ollama не имеет
pair-score endpoint). Модель скачивается **один раз на хост** и
монтируется как volume `./models/bge-reranker:/app/models/reranker:ro`
(как `docs/`, ADR-008); в git не коммитится (`models/` в `.gitignore`).

```bash
# скачать только нужный файл квантования (int8, 571 МБ) + tokenizer,
# не весь репозиторий (8.31 ГБ всех квантований):
python -c "from huggingface_hub import snapshot_download; snapshot_download('onnx-community/bge-reranker-v2-m3-ONNX', local_dir='./models/bge-reranker', allow_patterns=['onnx/model_quantized.onnx', 'tokenizer.json', 'sentencepiece.bpe.model', 'tokenizer_config.json', 'special_tokens_map.json'])"
```

Варианты квантования (в `backend/config.yaml` → `rerank.model_file`):
`model_quantized.onnx` (int8, 571 МБ, по умолчанию, CPU-оптимум),
`model_int8.onnx` (571 МБ), `model_q4.onnx` (1.25 ГБ), `model_fp16.onnx`
(1.14 ГБ), `model.onnx` (FP32, ~2.3 ГБ с `model.onnx_data`).
Tokenizer общий для всех — XLM-Roberta.

## Запуск

```bash
# Если включён вариант rerank (ToDo-13/06) — сначала скачать модель реранкера
# (см. «Модель реранкера» выше) в ./models/bge-reranker/. Иначе backend
# упадёт при стартовой загрузке InferenceSession (RetrievalError → 502).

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

Система следует ADR-001…ADR-014 (`.ai/adr/`, сводка в `DECISIONS.md`): локальная
работа без облачных сервисов (ADR-001), Qdrant как единственное векторное
хранилище (ADR-002), Ollama на хосте через `host.docker.internal` (ADR-003),
nginx: `/` → frontend, `/api` → backend (ADR-004), поток данных через backend
(ADR-005), документы read-only (ADR-008), env-граница `LLM_BASE_URL`/`LLM_MODEL`
(ADR-011), контракт `POST /ask` и журнал (ADR-012), автозапуск индексации
(ADR-013), фронтенд только через `/api` (ADR-010), cross-encoder реранкер через
ONNX Runtime с volume mount модели (ADR-014).
