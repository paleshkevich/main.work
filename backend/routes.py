"""Маршруты API (Шаг 6: API).

Контракты (общий префикс /api задаётся в main.py):
- GET  /api/health -> {status, qdrant: bool, ollama: bool};
- POST /api/index  -> {indexed_files, skipped_files, deleted_files, chunks};
- POST /api/search {query, limit=5} -> [{content, metadata, score}];
- POST /api/ask    {query, limit=5} -> {answer, sources: [{path, header, score}]}.

Контракт ТЗ (ADR-012) — отдельный router без префикса, монтируется в корне:
- POST /ask        (тело и ответ text/plain) -> ответ + блок «Источники:»
  с rel-путями; пустой поиск и LLM-отказ -> «В документах нет ответа»
  без блока источников; ошибки (422/501/502) — тоже text/plain.

Коды ошибок:
- 422: пустой query (или из одних пробелов), limit вне 1..50 (pydantic);
  для /ask — пустое тело;
- 502: Ollama/Qdrant/LLM недоступны (embed/search/generation) или LLM вернула
  некорректный ответ;
- 503: индексация уже выполняется (блокировка параллельного /api/index);
- 501: модель генерации не задана (пуста в config.yaml `llm.model` и env LLM_MODEL).

Подключения берутся из `settings.load_settings()` (config.yaml, ADR-005/009/011),
имена моделей в коде не хардкодятся. Генерация — OpenAI-совместимый
POST {llm.base_url}/chat/completions (ADR-011, ToDo-05); эмбеддинги — нативный
Ollama /api/embed. Пайплайн ADR-005: Парсер -> Backend -> Ollama -> Backend ->
Qdrant; каталог документов read-only (ADR-008).

Поиск вынесен в единый слой `retrieval` (ToDo-09): маршруты и журнал зовут
только `retrieval.search` (контракт SearchResult(found, queries)); здесь
остаётся лишь трансляция ошибок сервисов в HTTP-коды (502 Ollama/Qdrant).
"""

import re
import threading
from typing import List, Tuple

import query_log
import requests
import retrieval
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse
from llm_utils import is_context_overflow
from models import (
    AskRequest,
    AskResponse,
    AskSource,
    HealthResponse,
    IndexResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)
from retrieval import SearchResult
from retrieval.condense import condense_question
from settings import (
    DEFAULT_MAX_PROMPT_CHARS,
    DEFAULT_QUESTION_MAX_CHARS,
    Settings,
    load_settings,
)
from vector_db import indexer

router = APIRouter()

# Отдельный router без префикса: контрактный POST /ask (text/plain, ТЗ/ADR-012)
# монтируется в корень приложения, мимо /api. nginx этот путь не маршрутизирует
# (ADR-004 не меняется) — запрос идёт напрямую в backend :8000.
plain_router = APIRouter()

# Отказ-фраза ТЗ (дословно): пустой поиск и нормализованный LLM-отказ.
NO_ANSWER = "В документах нет ответа"

# Одновременно может выполняться только одна индексация: повторный запрос
# /api/index получает 503, не запускаясь параллельно.
_index_lock = threading.Lock()

# Таймаут генерации LLM: генерация ответа может быть заметно дольше эмбеддингов.
LLM_TIMEOUT = 300

SYSTEM_PROMPT = (
    "Ты — ассистент по базе документов. Отвечай по-русски, кратко и точно, "
    "опираясь только на приведённый контекст. Если ответа в контексте нет — "
    "так и напиши: „В документах нет ответа“. Не выдумывай факты, "
    "не добавляй информацию извне."
)

# Reasoning-блок qwen3 (<think>...</think>) вырезается из ответа модели:
# think: false — расширение Ollama, не-Ollama серверы могут его игнорировать.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


# Служебные ChatML-маркеры <|im_start|>/<|im_end|>: OpenAI-совместимый сервер
# может не отрезать их сам, тогда они протекают в content (ToDo-06).
_IM_TOKEN_RE = re.compile(r"<\|im_(?:start|end)\|>")

# REFUSAL-паттерны LLM-отказа: следуя system-промпту, модель начинает ответ с
# «В документах нет ответа» в разном обрамлении (кавычки, markdown-выделение,
# продолжение фразы). Начало ответа нормализуется к точной фразе ТЗ в _ask_core.
_REFUSAL_RE = re.compile(
    r"^[\W_]*(?:в|во)?\s*документах\s+нет\s+ответа", re.IGNORECASE
)


def _qdrant_available() -> bool:
    """Проверка доступности Qdrant: любой сбой -> False (ответ health остаётся 200)."""
    try:
        indexer._get_client().get_collections()
        return True
    except Exception:
        return False


def _ollama_available() -> bool:
    """Проверка доступности Ollama (GET /): любой сбой -> False."""
    try:
        base_url = load_settings().ollama.base_url
        requests.get(base_url + "/", timeout=5)
        return True
    except Exception:
        return False


def _raise_unavailable(exc: Exception, service: str) -> None:
    """Преобразовать ошибку недоступного сервиса в HTTP 502."""
    raise HTTPException(status_code=502, detail=f"{service} недоступен: {exc}")


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Доступность сервисов. Ответ всегда 200: каждый сервис — отдельный bool."""
    return HealthResponse(
        status="ok",
        qdrant=_qdrant_available(),
        ollama=_ollama_available(),
        search_mode=load_settings().search.mode,
    )


@router.post("/index", response_model=IndexResponse)
def index() -> IndexResponse:
    """Инкрементальная индексация каталога документов.

    Параллельные запуски блокируются: пока идёт индексация, повторный
    запрос получает 503. Ошибка Ollama/Qdrant -> 502.
    """
    if not _index_lock.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Индексация уже выполняется")
    try:
        s = load_settings()
        try:
            report = indexer.index_directory(s.docs.path)
        except (indexer.EmbeddingError, requests.exceptions.RequestException) as exc:
            _raise_unavailable(exc, "Ollama")
        except Exception as exc:
            _raise_unavailable(exc, "Qdrant")
        return IndexResponse(
            indexed_files=report.indexed_files,
            skipped_files=report.skipped_files,
            deleted_files=report.deleted_files,
            chunks=report.chunks,
        )
    finally:
        _index_lock.release()


def _retrieval_search(query: str, limit: int) -> SearchResult:
    """Единая точка поиска (ToDo-09): retrieval.search + маппинг ошибок в HTTP.

    Слой retrieval возвращает SearchResult (Found в порядке релевантности);
    здесь только трансляция ошибок сервисов в коды API: ошибки эмбеддинга
    (EmbeddingError/RequestException) -> 502 Ollama, ошибки хранилища
    (RetrievalError) -> 502 Qdrant. Непредвиденные исключения не глотаются —
    глобальный обработчик main.py отдаёт 500.
    """
    try:
        return retrieval.search(query, limit)
    except (indexer.EmbeddingError, requests.exceptions.RequestException) as exc:
        _raise_unavailable(exc, "Ollama")
    except retrieval.RetrievalError as exc:
        _raise_unavailable(exc, "Qdrant")


@router.post("/search", response_model=SearchResponse)
def search_endpoint(body: SearchRequest) -> SearchResponse:
    """Векторный поиск: top-k чанков с content, metadata и score.

    Длинный вход сжимается `condense_question` до `rewrite.question_max_chars`
    (ToDo-23, ADR-017) — формат-агностично, без LLM.
    """
    result = _retrieval_search(_condense(body.query), body.limit)
    return [
        SearchResultItem(content=f.text, metadata=f.metadata, score=f.score)
        for f in result.found
    ]


def _condense(query: str, max_chars: int | None = None) -> str:
    """Сжать длинный вход вопроса до бюджета LLM (ToDo-23, ADR-017).

    Бюджет `rewrite.question_max_chars` из Settings; в тестах, где Settings
    подменён стабом без секции rewrite, берётся дефолт.
    """
    if max_chars is None:
        rewrite = getattr(load_settings(), "rewrite", None)
        max_chars = getattr(rewrite, "question_max_chars", DEFAULT_QUESTION_MAX_CHARS)
    return condense_question(query, max_chars)


# Минимальный остаток бюджета промпта под контекст (символы): даже при
# крошечном llm.max_prompt_chars хотя бы один короткий чанк должен поместиться.
_MIN_CONTEXT_CHARS = 500


def _build_context(found: List, max_prompt_chars: int, question: str) -> str:
    """Собрать контекст из найденных чанков в пределах бюджета промпта.

    Бюджет `max_prompt_chars` (символы) покрывает system-промпт, вопрос и
    контекст. Чанки идут в порядке релевантности; дальние отбрасываются
    первыми, первый при необходимости усекается (ToDo-23, ADR-017).
    """
    overhead = len(SYSTEM_PROMPT) + len(question) + 64  # служебные строки промпта
    budget = max(_MIN_CONTEXT_CHARS, max_prompt_chars - overhead)
    blocks: List[str] = []
    used = 0
    sep = "\n\n---\n\n"
    for f in found:
        block = f"[{f.metadata.get('path', '')} | {f.metadata.get('header', '')}]\n{f.text}"
        add = len(block) + (len(sep) if blocks else 0)
        if used + add <= budget:
            blocks.append(block)
            used += add
            continue
        if not blocks:
            # первый чанк длиннее бюджета — усечь его текст
            header_line = f"[{f.metadata.get('path', '')} | {f.metadata.get('header', '')}]\n"
            room = max(0, budget - len(header_line))
            blocks.append(header_line + f.text[:room])
        break
    return sep.join(blocks)


def _call_llm(s: Settings, context: str, question: str):
    """Один вызов chat/completions; возвращает распарсенный JSON ответа."""
    body = {
        "model": s.llm.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Контекст:\n{context}\n\nВопрос: {question}"},
        ],
        "stream": False,
        "temperature": 0,
        "seed": 1,
        "max_tokens": s.llm.max_tokens,
        # Расширение Ollama: отключить reasoning у qwen3. Строгие
        # OpenAI-совместимые серверы игнорируют неизвестные поля.
        "think": False,
    }
    response = requests.post(s.llm.chat_url, json=body, timeout=LLM_TIMEOUT)
    response.raise_for_status()
    return response.json()


def _generate_answer(s: Settings, context: str, question: str) -> str:
    """Генерация ответа: OpenAI-совместимый POST {llm.base_url}/chat/completions.

    Адрес подставляется проверяющими через LLM_BASE_URL и не обязан быть
    нативной Ollama, поэтому endpoint — /chat/completions, а не /api/generate
    (ADR-011, ToDo-05). temperature=0 и seed=1 — воспроизводимость; max_tokens —
    из config.yaml (llm.max_tokens). `think: false` — расширение Ollama для
    отключения reasoning у qwen3; строгие OpenAI-совместимые серверы игнорируют
    неизвестные поля. Ошибки сети/HTTP -> HTTP 502; ответ без choices или с
    пустым content -> HTTP 502. Reasoning-блоки <think>...</think> вырезаются.

    ToDo-23 (ADR-017): при `400 exceed_context_size` — повтор с более сильным
    сжатием входа (контекст вдвое + вопрос 300, затем контекст вчетверо +
    вопрос 150); если не помогло — HTTP 413 «Запрос слишком длинный для
    модели» (не 502).
    """
    attempts = [
        (context, question),
        (context[: max(1, len(context) // 2)], question[:300]),
        (context[: max(1, len(context) // 4)], question[:150]),
    ]
    last_overflow: Exception | None = None
    data = None
    for ctx, q in attempts:
        try:
            data = _call_llm(s, ctx, q)
            break
        except requests.exceptions.RequestException as exc:
            if not is_context_overflow(exc):
                _raise_unavailable(exc, "LLM")
            last_overflow = exc
    if data is None:
        raise HTTPException(
            status_code=413,
            detail="Запрос слишком длинный для модели",
        ) from last_overflow
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        content = None
    if not isinstance(content, str) or not content.strip():
        raise HTTPException(status_code=502, detail="LLM вернула некорректный ответ")
    # Вырезаем reasoning-блоки (см. _THINK_RE), затем ChatML-маркеры
    # <|im_start|>/<|im_end|>, которые сервер мог не отрезать сам (ToDo-06).
    answer = _THINK_RE.sub("", content)
    answer = _IM_TOKEN_RE.sub("", answer).strip()
    if not answer:
        raise HTTPException(status_code=502, detail="LLM вернула некорректный ответ")
    return answer


def _log_ask(question: str, answer: str, result: SearchResult) -> None:
    """Журнал запросов ТЗ (ToDo-07): одна JSON-строка в logs/queries.jsonl.

    found — все результаты поиска (не только top-5) в итоговом порядке
    релевантности: file — Found.file (metadata.path, rel-путь от docs/ после
    ToDo-04); text — контент чанка; queries — фактически использованные
    запросы из SearchResult.queries ( ToDo-09; без rewriting — [question]).
    Вызывается в ядре _ask_core, чтобы /ask и /api/ask логировались ровно
    один раз в единый журнал. Журнал — телеметрия: log_query не бросает,
    сбой записи не влияет на HTTP-ответ.
    """
    found = [
        {"file": f.file, "text": f.text, "score": f.score} for f in result.found
    ]
    query_log.log_query(question, result.queries, found, answer)


def _ask_core(query: str, limit: int = 8) -> Tuple[str, SearchResult]:
    """Общее ядро ask-маршрутов (ToDo-06): поиск -> контекст -> генерация.

    Эксперимент ToDo-13/02 (вариант topk): лимит по умолчанию 8 чанков в
    промпт (было 5), согласован с dense.search; /api/ask с явным limit в
    теле не меняется (контракт ADR-010/012).
    Возвращает (answer, SearchResult): чанки, вошедшие в контекст, в порядке
    релевантности. Пустой поиск -> (NO_ANSWER, пустой SearchResult) без вызова
    LLM. LLM-отказ (REFUSAL-паттерн из system-промпта «В документах нет
    ответа») нормализуется к точной фразе ТЗ — оба маршрута (/ask и /api/ask)
    дают одинаковый answer. Каждый отвечённый вопрос (включая отказы)
    дописывается в журнал logs/queries.jsonl (_log_ask, ToDo-07); при 502
    (LLM/сервисы недоступны) записи нет. 501 — модель генерации не задана;
    502 — Ollama/Qdrant/LLM недоступны или LLM вернула некорректный ответ.
    """
    s = load_settings()
    llm_model = s.llm.model
    if not llm_model or not llm_model.strip():
        raise HTTPException(
            status_code=501,
            detail="Модель генерации не задана (llm.model в config.yaml "
            "или env LLM_MODEL)",
        )

    result = _retrieval_search(_condense(query), limit)
    if not result.found:
        # Пустой результат поиска — не ошибка запроса: отказ-фраза ТЗ без
        # генерации (LLM не вызывается вовсе). Отказ тоже пишем в журнал.
        answer = NO_ANSWER
        _log_ask(query, answer, result)
        return answer, SearchResult(found=[], queries=result.queries)
    # ToDo-23 (ADR-017): длинный вопрос сжимается один раз и уходит во все
    # LLM-вызовы (поиск выше, генерация ниже); в журнал пишется полный
    # исходный question (контракт eval/run.py) и фактически ушедшие queries.
    condensed = _condense(query)
    max_prompt = getattr(s.llm, "max_prompt_chars", DEFAULT_MAX_PROMPT_CHARS)
    context = _build_context(result.found, max_prompt, condensed)
    answer = _generate_answer(s, context, condensed)
    if _REFUSAL_RE.match(answer):
        answer = NO_ANSWER
    _log_ask(query, answer, result)
    return answer, result


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    """JSON-версия для фронтенда (ADR-010): контракт AskResponse сохранён.

    Пустой поиск -> 200, answer = «В документах нет ответа», sources=[]
    (фронтенд пропускает блок «Источники»), LLM не вызывается. `sources` —
    ровно те чанки, которые вошли в контекст. Пайплайн общий с /ask —
    `_ask_core` (ToDo-06).
    """
    answer, result = _ask_core(body.query, body.limit)
    return AskResponse(
        answer=answer,
        sources=[
            AskSource(
                path=f.file,
                header=f.header,
                score=f.score,
            )
            for f in result.found
        ],
    )


def _format_plain_answer(answer: str, result: SearchResult) -> str:
    """Ответ в формате ТЗ: answer + блок «Источники» с rel-путями.

    Пути — уникальные Found.file (metadata.path) чанков контекста в порядке
    релевантности (indexer хранит в metadata.path относительные POSIX-пути
    от корня docs/). При отказе («В документах нет ответа») блок источников
    не добавляется.
    """
    if answer == NO_ANSWER:
        return NO_ANSWER
    paths: List[str] = []
    for found in result.found:
        path = found.file.strip()
        if path and path not in paths:
            paths.append(path)
    if not paths:
        return answer
    return answer + "\n\nИсточники:\n- " + "\n- ".join(paths)


@plain_router.post("/ask")
async def ask_plain(request: Request) -> Response:
    """Контракт ТЗ (ADR-012): POST /ask — тело и ответ text/plain.

    Тело читается как bytes -> utf-8: длинные вопросы (письмо >16k токенов)
    валидны. Пустое тело -> 422 text/plain. Ошибки ядра (501/502) перехватываются
    и отдаются как text/plain — контракт «оба text/plain», ответ не должен быть
    похож на JSON (проверка run.py:137). Запись в журнал queries.jsonl —
    внутри _ask_core (ToDo-07).
    """
    question = (await request.body()).decode("utf-8")
    if not question.strip():
        return PlainTextResponse("Пустой вопрос", status_code=422)
    try:
        answer, result = _ask_core(question)
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, str) else "Ошибка обработки запроса"
        return PlainTextResponse(detail, status_code=exc.status_code)
    return PlainTextResponse(
        _format_plain_answer(answer, result),
        media_type="text/plain; charset=utf-8",
    )
