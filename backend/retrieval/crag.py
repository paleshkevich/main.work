"""Вариант crag: двухраундовый поиск по порогу уверенности top-1 (ToDo-13/07).

Гипотеза: при низком Cosine `score` top-1 (ниже `crag.threshold`, дефолт 0.75)
первый dense-поиск, скорее всего, промахнулся — срабатывает второй раунд:
- длинный запрос (больше `rewrite.threshold_chars`, тот же порог, что в
  ToDo-13/03): LLM расширяет запрос синонимами (`expand_query`) и dense-поиск
  идёт по расширенному запросу с `crag.top_k` (дефолт 20);
- короткий запрос: dense-поиск по тому же запросу с `crag.top_k`.

ToDo-21: `limit` в `crag.search` значит «чанков в промпт» — как в dense/hybrid
и в контрактах `/ask`/`/api/ask`: round2 возвращает пул `crag.top_k`
кандидатов, но `SearchResult.found` усекается до `crag_context_chunks(limit)`
(дефолт = `limit`; секция `crag.context_chunks` в config.yaml переопределяет).
`crag.top_k` — внутренний размер пула round2, `limit` — финальный размер
контекста, единый для всех режимов (ADR-016).

Round1 и round2 — `dense.search` (Cosine): шкала `Found.score` единая в обоих
раундах, журнал queries.jsonl консистентен. Финал по ADR-016 (ToDo-19):
round2 = `dense.search` — ToDo-17 (round1=fusion) провален (85 correct vs 96
у crag-dense), ToDo-18 (round2=fusion) роста не дал (96 == 96, BM25 в round2
неотличим от dense — fusion включает dense-prefetch). `fusion.fuse` остаётся
только для `SEARCH_MODE=hybrid` (ADR-015); зависимость от payload TEXT-индекса
на `content` в crag не нужна — как на момент съёмки эталона `crag.json`
(96/74/9.5/6224).

Калибровка порога — по прогону bge-m3-dense (коммит 2ca8848): p25 score
top-1 = 0.7979, медиана 0.8161; порог 0.75 ниже p10 (0.5654) -> второй раунд
срабатывает только на явных промахах.

Если второй раунд пуст — возвращается результат первого (не ухудшать);
если порог не сработал — первый раунд как есть (queries = [query]).

Ошибки пробрасываются как есть — HTTP-коды ставит routes.py:
- requests.RequestException (сеть/HTTP к LLM expansion) -> 502 «Ollama
  недоступен»; ValueError при пустом content -> 500 (как extract_query);
- ошибки эмбеддинга/хранилища dense-поиска — семантика dense.py.
"""

import requests as requests_lib
from settings import load_config, load_settings

from . import SearchResult
from .rewrite import _IM_TOKEN_RE, _THINK_RE

# Дефолты, если секция crag в config.yaml отсутствует или некорректна
# (crag — оптимизация, падать из-за неё нельзя, как и rewrite).
DEFAULT_CRAG_THRESHOLD = 0.75
DEFAULT_CRAG_TOP_K = 20

# Промпт расширения: синонимы и ключевые термины, без ответа и без пояснений.
# Не путать с EXTRACT_PROMPT из rewrite.py: тот сжимает длинное письмо,
# здесь — расширение короткого запроса для второго раунда.
EXPAND_PROMPT = (
    "Расширь поисковый запрос синонимами и ключевыми терминами на русском "
    "языке, чтобы найти релевантные документы. Ответь только расширенным "
    "запросом, без кавычек, без пояснений и без ответа на вопрос."
)

# Таймаут вызова LLM на расширение — как в rewrite.py (REWRITE_TIMEOUT).
REWRITE_TIMEOUT = 300

# Reasoning-блоки qwen3 (блок в угловых скобках think) и ChatML-маркеры
# отрезаются так же,
# как в rewrite.py (общие регэкспы импортируются, не дублируются).


def crag_threshold() -> float:
    """Порог уверенности из config.yaml `crag.threshold` (Cosine score top-1).

    Сырой dict из load_config(): секция Settings для crag не заводилась
    (ToDo-13/07 правит только слой retrieval). Конфиг недоступен/секция
    отсутствует -> DEFAULT_CRAG_THRESHOLD; кривое значение (не float / <= 0) —
    тоже дефолт: crag — оптимизация, падать из-за неё нельзя.
    """
    try:
        node = load_config().get("crag")
        value = float(node.get("threshold")) if isinstance(node, dict) else None
        return value if value and value > 0 else DEFAULT_CRAG_THRESHOLD
    except Exception:
        return DEFAULT_CRAG_THRESHOLD


def crag_top_k() -> int:
    """top_k второго раунда из config.yaml `crag.top_k`.

    Аналогично crag_threshold(): некорректное значение (не int / <= 0) —
    дефолт DEFAULT_CRAG_TOP_K.
    """
    try:
        node = load_config().get("crag")
        value = int(node.get("top_k")) if isinstance(node, dict) else None
        return value if value and value > 0 else DEFAULT_CRAG_TOP_K
    except Exception:
        return DEFAULT_CRAG_TOP_K


def crag_context_chunks(limit: int) -> int:
    """Число чанков в промпт после round2 (config.yaml `crag.context_chunks`).

    Дефолт = limit (усечение до запрошенного размера контекста, как в
    dense); секция crag.context_chunks в config.yaml переопределяет
    (больше кандидатов в промпте, чем limit). Некорректное значение
    (не int / <= 0) или недоступный конфиг — limit: crag — оптимизация,
    падать из-за неё нельзя (как и остальные параметры crag).
    """
    try:
        node = load_config().get("crag")
        value = int(node.get("context_chunks")) if isinstance(node, dict) else None
        return value if value and value > 0 else limit
    except Exception:
        return limit


def expand_query(query: str) -> str:
    """Расширить поисковый запрос синонимами (LLM, второй раунд crag).

    LLM-вызов через тот же OpenAI-совместимый API, что и генерация ответа
    (llm.chat_url из Settings, ADR-011): temperature=0, seed=1 —
    воспроизводимость; `think: false` — расширение Ollama против
    reasoning-блоков qwen3 (не-Ollama серверы поле игнорируют).
    """
    s = load_settings()
    body = {
        "model": s.llm.model,
        "messages": [
            {"role": "user", "content": EXPAND_PROMPT + "\n\nЗапрос: " + query},
        ],
        "stream": False,
        "temperature": 0,
        "seed": 1,
        "max_tokens": s.llm.max_tokens,
        "think": False,
    }
    response = requests_lib.post(s.llm.chat_url, json=body, timeout=REWRITE_TIMEOUT)
    response.raise_for_status()
    data = response.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        content = None
    if not isinstance(content, str) or not content.strip():
        raise ValueError("LLM вернула некорректный ответ на расширение запроса")
    # Reasoning-блоки (блок в угловых скобках think) и ChatML-маркеры
    # отрезаются, как в rewrite.py.
    return _THINK_RE.sub("", _IM_TOKEN_RE.sub("", content)).strip()


def search(query: str, limit: int = 8) -> SearchResult:
    """Двухраундовый поиск по порогу уверенности top-1 (ToDo-13/07, ToDo-19).

    Первый раунд — `dense.search` (Cosine, ToDo-13/07) исходного запроса с
    `limit`. Если выдача пустая, score top-1 < 0 (защита от некорректного
    скоринга) или score >= `crag.threshold` (Cosine, 0.75) — возвращаем первый
    раунд (queries = [query]). Иначе второй раунд — снова `dense.search`
    (ToDo-19, единая Cosine-шкала `Found.score` в обоих раундах, как в
    ADR-016 и в замере эталона `crag.json` 96/74):
    - длинный запрос (len > rewrite.threshold_chars): dense-поиск по
      расширенному LLM запросу с `crag.top_k`, queries = [query, expanded];
    - короткий: dense-поиск по тому же запросу с `crag.top_k`, queries =
      [query] (запрос не менялся — в журнал уходит один).
    Пустой второй раунд -> первый (не ухудшать, queries = [query]).

    ToDo-21 (семантика limit): round2 возвращает пул `crag.top_k`
    кандидатов, но `SearchResult.found` усекается до
    `crag_context_chunks(limit)` — дефолт `limit`, `config.yaml
    crag.context_chunks` переопределяет. `limit` значит «чанков в
    промпт» во всех режимах (dense/hybrid/crag, ADR-016); `crag.top_k` —
    внутренний размер пула round2.

    Примечания: ToDo-17 (round1=fusion, триггер по RRF-порогу) провален —
    85 correct vs 96 у crag-dense, round1 возвращён к dense; ToDo-18
    (round2=fusion, ToDo-18/01) роста не дал — 96 == 96, BM25 в round2
    неотличим от dense (fusion включает dense-prefetch). Финал по ADR-016 —
    dense round1 + dense round2; `fusion.fuse` остаётся только для
    `SEARCH_MODE=hybrid` (ADR-015).
    """
    from .dense import search as _dense_search
    from .rewrite import threshold_chars

    first = _dense_search(query, limit=limit)
    # Триггер 2-го раунда: low-confidence top-1 по Cosine-шкале
    # (round1=dense). crag.threshold 0.75 откалиброван ниже p10
    # (коммит 2ca8848, p10 0.5654) — 2-й раунд только на явных промахах.
    if (
        not first.found
        or first.found[0].score < 0
        or first.found[0].score >= crag_threshold()
    ):
        return first
    if len(query) > threshold_chars():
        expanded = expand_query(query)
        second = _dense_search(expanded, limit=crag_top_k())
        if not second.found:
            return first
        ctx = crag_context_chunks(limit)
        return SearchResult(found=second.found[:ctx], queries=[query, expanded])
    second = _dense_search(query, limit=crag_top_k())
    if not second.found:
        return first
    ctx = crag_context_chunks(limit)
    return SearchResult(found=second.found[:ctx], queries=[query])
