"""Вариант crag: двухраундовый поиск по порогу уверенности top-1 (ToDo-13/07).

Гипотеза: при низком Cosine `score` top-1 (ниже `crag.threshold`, дефолт 0.75)
первый dense-поиск, скорее всего, промахнулся — срабатывает второй раунд:
- длинный запрос (больше `rewrite.threshold_chars`, тот же порог, что в
  ToDo-13/03): LLM расширяет запрос синонимами (`expand_query`) и dense идёт
  по расширенному запросу с `crag.top_k` (дефолт 20);
- короткий запрос: тот же запрос, но `top_k` увеличен до `crag.top_k`
  (релевантный чанк мог не попасть в топ-8 первого раунда).

Если второй раунд пуст — возвращается результат первого (не ухудшать);
если порог не сработал — первый раунд как есть (queries = [query]).

Калибровка порога — по прогону bge-m3-dense (коммит 2ca8848): p25 score
top-1 = 0.7979, медиана 0.8161; порог 0.75 ниже p10 (0.5654) -> второй раунд
срабатывает только на явных промахах.

Порог 2-го раунда зависит от шкалы round1 (ToDo-17/01): при round1=fusion
score — это RRF (~1/(60+rank), порядок 0.016), к которому `crag.threshold`
(0.75, Cosine) неприменим. Для fusion используется отдельный порог
`crag.hybrid_threshold` (RRF-шкала); дефолт 0.0 — 2-й раунд выключен, пока
порог не откалиброван через eval (ToDo-17/04). `crag.threshold` остаётся
порогом Cosine для round1=dense.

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
# Порог 2-го раунда на RRF-шкале (round1=fusion); 0.0 — 2-й раунд выключен
# до калибровки через eval (ToDo-17/04).
DEFAULT_CRAG_HYBRID_THRESHOLD = 0.0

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

# Reasoning-блоки qwen3 (<think>...</think>) и ChatML-маркеры отрезаются так же,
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


def crag_hybrid_threshold() -> float:
    """Порог уверенности top-1 на RRF-шкале: config.yaml `crag.hybrid_threshold`.

    Применим при round1=fusion (score — RRF ~1/(60+rank), порядок 0.016),
    отдельный от `crag.threshold` (Cosine, round1=dense). По образцу
    crag_threshold(): секция Settings для crag не заводилась. Конфиг
    недоступен/секция отсутствует или значение некорректно (не float / <= 0)
    -> DEFAULT_CRAG_HYBRID_THRESHOLD (0.0 — 2-й раунд выключен до калибровки,
    ToDo-17/04): crag — оптимизация, падать из-за неё нельзя.
    """
    try:
        node = load_config().get("crag")
        value = float(node.get("hybrid_threshold")) if isinstance(node, dict) else None
        return value if value and value > 0 else DEFAULT_CRAG_HYBRID_THRESHOLD
    except Exception:
        return DEFAULT_CRAG_HYBRID_THRESHOLD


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
    # Reasoning-блоки (<think>...</think>) и ChatML-маркеры отрезаются, как в rewrite.py.
    return _THINK_RE.sub("", _IM_TOKEN_RE.sub("", content)).strip()


def search(query: str, limit: int = 8) -> SearchResult:
    """Двухраундовый поиск по порогу уверенности top-1 (ToDo-13/07, ToDo-17/02).

    Первый раунд — `fusion.fuse` (dense + BM25 + server-side RRF Qdrant,
    ToDo-17/01) исходного запроса с `limit`. Если выдача пустая или
    RRF-score top-1 >= порога (`crag.hybrid_threshold`, RRF-шкала) —
    возвращаем первый раунд (queries = [query]); score top-1 < 0 — защита
    от некорректного скоринга (RRF > 0, но на случай сбоя Qdrant), второй
    раунд не запускается. Дефолт `hybrid_threshold = 0.0` -> 2-й раунд
    выключен (score >= 0 всегда) до калибровки через eval (ToDo-17/04):
    crag = чистый hybrid. Иначе второй раунд:
    - длинный запрос (len > rewrite.threshold_chars): fuse по расширенному
      LLM запросу с `crag.top_k`, queries = [query, expanded];
    - короткий: fuse по тому же запросу с `crag.top_k`, queries = [query]
      (запрос не менялся — в журнал уходит один).
    Пустой второй раунд -> первый (не ухудшать, queries = [query]).

    `crag.threshold` (Cosine, 0.75) — порог для round1=dense; при
    round1=fusion score — RRF (~1/(60+rank)), к нему неприменим.
    """
    from .fusion import fuse
    from .rewrite import threshold_chars

    first = fuse(query, limit=limit)
    # Триггер 2-го раунда: low-confidence top-1 по RRF-шкале.
    # score < 0 — защита от некорректного скоринга (RRF > 0, но
    # на случай сбоя Qdrant); hybrid_threshold = 0.0 → 2-й раунд
    # выключен (score >= 0 всегда) до калибровки (ToDo-17/04).
    if (
        not first.found
        or first.found[0].score < 0
        or first.found[0].score >= crag_hybrid_threshold()
    ):
        return first
    if len(query) > threshold_chars():
        expanded = expand_query(query)
        second = fuse(expanded, limit=crag_top_k())
        if not second.found:
            return first
        return SearchResult(found=second.found, queries=[query, expanded])
    second = fuse(query, limit=crag_top_k())
    if not second.found:
        return first
    return SearchResult(found=second.found, queries=[query])
