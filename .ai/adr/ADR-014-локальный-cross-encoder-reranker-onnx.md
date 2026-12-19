## ADR-014: Локальный cross-encoder реранкер через ONNX Runtime

**Контекст:** Эксперимент ToDo-13/06 (вариант `rerank`): после retrieval top-50
cross-encoder (ранжирование пар «запрос-чанк») гипотетически точнее, чем
косинусная близость dense, и должен поднимать `correct%` при тех же `found`.
База сравнения — `crag` (ToDo-13/07, correct 96 / search 74). Реранк, в отличие
от crag, не переписывает запрос, а переупорядочивает уже найденных кандидатов
по честной парной релевантности.

Ollama для чистого cross-encoder не подходит: `/api/embed` принимает одиночный
текст и возвращает эмбеддинги (bi-encoder), а cross-encoder требует пару
`(query, document)` → скалярный скор релевантности. Помеченные как `embedding`
Ollama-модели (например, `qllama/bge-reranker-v2-m3`) — это bi-encoder,
преимущество реранкера на них теряется. Облачные rerank-API запрещены (ADR-001).

**Статус:** Принято

**Решение:**
- Cross-encoder выполняется в контейнере `backend` через **ONNX Runtime**
  (CPU, `CPUExecutionProvider`): лёгкая зависимость (~50 МБ, без `torch`).
  Модель — `bge-reranker-v2-m3` (XLM-Roberta, мультиязычный, целевой кандидат
  ToDo-09/ADR-011), ONNX-сборка `onnx-community/bge-reranker-v2-m3-ONNX`,
  квантование int8 `model_quantized.onnx` (571 МБ): ~4× меньше RAM, чем FP32,
  при минимальной потере точности на реранк-задаче.
- Модель скачивается **один раз на хост** командой
  `huggingface_hub.snapshot_download` с `allow_patterns` (только нужный файл
  квантования + tokenizer, не весь репозиторий 8.31 ГБ) и монтируется в
  backend как volume **read-only** `./.models/bge-reranker:/app/models/
  reranker:ro` — по образцу `docs/` (ADR-008). Модель не скачивается при
  старте контейнера и при сборке образа; каталоги `models/` и `.models/` в
  `.gitignore`. Токенизация XLM-Roberta целиком в `tokenizer.json`
  (в репо `sentencepiece.bpe.model` отсутствует).
- Все параметры реранкера — в `backend/config.yaml` (секция `rerank`):
  репозиторий HF (`model_hf_repo`), путь ONNX-файла внутри контейнера
  (`model_path`), имя файла квантования (`model_file`, можно сменить на
  `model.onnx`/`model_q4.onnx` и т.п.), путь tokenizer, `top_n` (K в промпт),
  `max_length` (1024 — чанк корпуса ~600 токенов + запрос; 512 отрезало бы
  хвост чанка), `top_k_retrieve` (50 кандидатов из dense перед реранком).
  Имена моделей в `.py` не хардкодятся (ADR-011).
- Токенизатор (`tokenizers.Tokenizer` из `tokenizer.json`) получает явно
  включённые `enable_truncation(max_length)` и `enable_padding(length)`:
  у ONNX-сборок они по умолчанию отключены, без truncation длинные чанки
  валят инференс, без padding некорректен batch.
- Пайплайн (единая точка `retrieval.search`, контракт ToDo-09): dense-поиск
  top-50 (`bge-m3` 1024d, как `bge-m3-dense`/`crag`) → cross-encoder реранк
  пар `(query, chunk)` → top-K (`rerank.top_n`, дефолт 8) в промпт.
  `SearchResult.found` — итоговый порядок после реранка (score — скор
  реранкера); `SearchResult.queries` — ровно `[query]` (запрос не
  переписывается), журнал `queries.jsonl` получает исходный вопрос.
- `InferenceSession` + `Tokenizer` создаются один раз (ленивый singleton под
  локом), переиспользуются между запросами; ошибки загрузки/инференса →
  `RetrievalError` → 502 в routes.py.
- Инференс блокирующий (~150–800 мс на батч на CPU): маршруты `/ask` и
  `/api/ask` вызывают ядро через `await asyncio.to_thread(...)`, чтобы
  `session.run()` не блокировал event loop. Сам `retrieval.search` остаётся
  синхронным (контракт SearchResult, тесты без async).

**Альтернативы и компромиссы:**
- Альтернатива 1: Ollama как инференс реранкера. Не выбран: нет pair-score
  endpoint, `/api/embed` — bi-encoder (см. Контекст).
- Альтернатива 2: PyTorch/sentence-transformers в контейнере. Не выбран:
  образ backend вырастает на ~2 ГБ; ONNX Runtime даёт тот же инференс
  при ~50 МБ зависимостей.
- Альтернатива 3: Скачивание модели при старте контейнера/сборке образа.
  Не выбран: медленный старт, повторные скачивания, зависимость от сети;
  volume mount с хоста повторяет проверенную схему ADR-008.
- Компромисс: дополнительная RAM в backend под int8-модель (~600 МБ) и
  латентность +150–800 мс на запрос — приемлемо при бюджете ответа до
  5 минут (ADR-012); `max_length=1024` ограничивает квадратичную стоимость
  внимания (8192 — недопустимо долго на CPU).

**Совместимость:** ADR-001 (локально, без облака), ADR-002 (Qdrant и
payload `content` + `metadata` не меняются), ADR-003 (Ollama на хосте не
трогается, контейнер Ollama не добавляется), ADR-005 (поток данных через
Backend), ADR-008 (read-only volume mount), ADR-011 (модели в config.yaml,
env `LLM_BASE_URL`/`LLM_MODEL` не затронуты). Порты и маршрутизация nginx
(ADR-004/ADR-012) не меняются.

**Решение принято 2026-12-19**
