"""Cross-encoder реранк поверх кандидатов dense-поиска (ToDo-13/06).

Гипотеза: после retrieval top-50 cross-encoder (ранжирование пар
«запрос-чанк») точнее, чем косинусная близость dense, и поднимает correct%
при тех же found. В отличие от crag (ToDo-13/07) запрос не переписывается —
переупорядочиваются уже найденные кандидаты по честной парной релевантности.

Способ инференса — ONNX Runtime в backend (решение владельца): Ollama не имеет
pair-score endpoint (`/api/embed` принимает одиночный текст — bi-encoder),
а cross-encoder требует пару `(query, document)` -> скалярный скор. Модель —
`bge-reranker-v2-m3` (XLM-Roberta, мультиязычный), ONNX-сборка под CPU:
репозиторий и файл квантования берутся из `config.yaml` (секция `rerank`,
ADR-011), в `.py` не хардкодятся. Инференс синхронный и блокирующий —
маршруты вызывают его через `asyncio.to_thread` (routes.py), чтобы
`session.run()` не блокировал event loop.

Размещение модели — volume mount с хоста (`./.models/bge-reranker:/app/models/
reranker:ro`, как docs/ по ADR-008): модель скачивается один раз на хост через
`huggingface_hub.snapshot_download` с `allow_patterns` (только нужный файл
квантования + tokenizer, не весь репо), не при старте контейнера и не при
сборке образа. Токенизация XLM-Roberta целиком в `tokenizer.json`
(в HF-репо `sentencepiece.bpe.model` нет — `spm_path` не используется).

Загрузка: `InferenceSession` + `Tokenizer` создаются один раз (ленивый
singleton под локом), переиспользуются между запросами. Ошибки загрузки
(нет модели / нет onnxruntime) и инференса -> `RetrievalError` -> 502 в
routes.py. `queries` результата — ровно `[query]`: реранк не переписывает
запрос, журнал queries.jsonl получает исходный вопрос.
"""

import threading
from dataclasses import replace
from typing import List, Optional, Tuple

from settings import load_config

from . import Found, RetrievalError, SearchResult

# Дефолты, если секция rerank в config.yaml отсутствует или некорректна.
# Значения согласованы с задачей ToDo-13/06 (owner-зафиксированные):
# int8-квантование 571 МБ, чанк корпуса ~600 токенов + запрос -> max_length 1024.
DEFAULT_MODEL_HF_REPO = "onnx-community/bge-reranker-v2-m3-ONNX"
DEFAULT_MODEL_PATH = "/app/models/reranker/model_int8.onnx"
DEFAULT_TOKENIZER_PATH = "/app/models/reranker/tokenizer.json"
DEFAULT_TOP_N = 8
DEFAULT_MAX_LENGTH = 1024
DEFAULT_TOP_K_RETRIEVE = 50

# Ленивый singleton (InferenceSession + Tokenizer): создание ~секунды,
# переиспользуется между запросами; доступ из потоков (to_thread) — под локом.
_RERANKER: Optional[Tuple] = None
_RERANKER_LOCK = threading.Lock()


def _rerank_section() -> dict:
    """Секция `rerank` из config.yaml (сырой dict) или {} — не падать."""
    try:
        node = load_config().get("rerank")
        return node if isinstance(node, dict) else {}
    except Exception:
        return {}


def _int_param(name: str, default: int) -> int:
    """Целочисленный параметр секции rerank; кривое значение (не int / <= 0) —
    дефолт: реранк — оптимизация, из-за конфига падать нельзя."""
    value = _rerank_section().get(name)
    try:
        value = int(value)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def rerank_top_n() -> int:
    """Сколько чанков оставить после реранка (`rerank.top_n`, дефолт 8)."""
    return _int_param("top_n", DEFAULT_TOP_N)


def max_length() -> int:
    """max_length токенизатора (`rerank.max_length`, дефолт 1024).

    512 отрезало бы хвост чанка (чанк корпуса ~600 токенов + запрос);
    1024 покрывает пару `(query, chunk)` с запасом.
    """
    return _int_param("max_length", DEFAULT_MAX_LENGTH)


def top_k_retrieve() -> int:
    """Сколько кандидатов взять из dense перед реранком
    (`rerank.top_k_retrieve`, дефолт 50)."""
    return _int_param("top_k_retrieve", DEFAULT_TOP_K_RETRIEVE)


def model_path() -> str:
    """Путь к ONNX-файлу модели внутри контейнера (`rerank.model_path`)."""
    return str(_rerank_section().get("model_path") or DEFAULT_MODEL_PATH)


def tokenizer_path() -> str:
    """Путь к tokenizer.json внутри контейнера (`rerank.tokenizer_path`)."""
    return str(_rerank_section().get("tokenizer_path") or DEFAULT_TOKENIZER_PATH)


def reset_reranker() -> None:
    """Сброс singleton (тесты, смена config.yaml): следующая загрузка пересоздаст
    InferenceSession/Tokenizer из актуальных настроек."""
    global _RERANKER
    with _RERANKER_LOCK:
        _RERANKER = None


def _load_reranker() -> Tuple:
    """Ленивая загрузка реранкера: (InferenceSession, Tokenizer, max_length).

    Импорты onnxruntime/tokenizers внутри функции: без зависимостей модуль
    импортируется (тесты подменяют сессию), а в рантайме отсутствие пакета
    даёт понятный RetrievalError -> 502, а не падение импорта backend.
    Токенизатору явно включаются truncation и padding на max_length: у многих
    ONNX-сборок в tokenizer.json они по умолчанию отключены — без truncation
    длинные чанки валят инференс, без padding некорректен batch.
    """
    global _RERANKER
    with _RERANKER_LOCK:
        if _RERANKER is None:
            length = max_length()
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer
            except ImportError as exc:
                raise RetrievalError(
                    f"Зависимости реранкера не установлены (onnxruntime/"
                    f"tokenizers): {exc}"
                ) from exc
            try:
                session = ort.InferenceSession(
                    model_path(), providers=["CPUExecutionProvider"]
                )
                tokenizer = Tokenizer.from_file(tokenizer_path())
            except Exception as exc:
                raise RetrievalError(f"Модель реранкера недоступна: {exc}") from exc
            tokenizer.enable_truncation(max_length=length)
            tokenizer.enable_padding(length=length)
            _RERANKER = (session, tokenizer, length)
        return _RERANKER


def _score_candidates(query: str, candidates: List[Found]) -> List[float]:
    """Скор пары (query, chunk) для каждого кандидата через cross-encoder.

    Формат входа/выхода соответствует ONNX-сборкам bge-reranker: input_ids/
    attention_mask (token_type_ids добавляется, если модель его ждёт),
    на выходе логит на пару — форма (batch, 1) или (batch,).
    """
    session, tokenizer, _ = _load_reranker()
    pairs = [(query, candidate.text) for candidate in candidates]
    encodings = tokenizer.encode_batch(pairs)
    feed = {
        "input_ids": [enc.ids for enc in encodings],
        "attention_mask": [enc.attention_mask for enc in encodings],
    }
    input_names = {inp.name for inp in session.get_inputs()}
    if "token_type_ids" in input_names:
        feed["token_type_ids"] = [enc.type_ids for enc in encodings]
    try:
        outputs = session.run(None, feed)
    except Exception as exc:
        raise RetrievalError(f"Ошибка инференса реранкера: {exc}") from exc
    raw = outputs[0]
    return [
        float(score[0]) if hasattr(score, "__len__") else float(score) for score in raw
    ]


def rerank(query: str, candidates: List[Found], top_n: Optional[int] = None) -> SearchResult:
    """Переупорядочить кандидатов по убыванию cross-encoder score (ToDo-13/06).

    Каждый кандидат скорится парой `(query, candidate.text)`; выдача
    сортируется по убыванию скора реранкера и усекается до `top_n`
    (None -> `rerank.top_n` из config.yaml, дефолт 8). Итоговый скор чанка —
    скор реранкера (не dense-косинус). `queries` — ровно `[query]`:
    реранк не переписывает запрос. Пустые кандидаты -> пустой `found`
    (отказ ТЗ) без вызова инференса. Ошибки загрузки/инференса ->
    RetrievalError (502 в routes.py).
    """
    if not candidates:
        return SearchResult(found=[], queries=[query])
    scores = _score_candidates(query, candidates)
    ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)
    limit = rerank_top_n() if top_n is None else max(0, int(top_n))
    found = [replace(candidate, score=float(score)) for candidate, score in ranked[:limit]]
    return SearchResult(found=found, queries=[query])
