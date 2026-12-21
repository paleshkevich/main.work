## ADR-016: crag поверх hybrid (round1 = dense+BM25+RRF)

**Статус:** Принято (обновлено 2026-12-21: финальное решение владельца —
тема каскада закрыта, crag-dense — финальный лучший; код приведён к
ADR-016 в ToDo-19: round2 = `dense.search`, `fusion.fuse` из crag убран —
остался только для `SEARCH_MODE=hybrid`, ADR-015)

**Контекст:** Эксперименты ToDo-13 дали два рабочих варианта поиска: `crag`
(двухраундовый dense, round1 = dense, порог Cosine top-1 = 0.75, замер
96/74/9.5/6224 — лучший) и `hybrid` (dense+BM25+серверный RRF Qdrant,
85/74/7.8/2862 — «не помог» по correct, но дешевле по токенам).
Возникло предложение объединить их в каскад: round1 crag заменить на
hybrid, round2 (expand_query для длинных / top_k для коротких) оставить
без изменений по структуре. Наивный каскад «hybrid → crag при пустом
результате» имеет три проблемы:
- дублирование dense-прохода: round1 crag — это dense, а гибрид уже
  включает dense;
- триггер «пусто» почти никогда не срабатывает — dense практически
  всегда возвращает какие-то результаты;
- порог crag 0.75 задан в Cosine-шкале и несовместим с RRF
  (~1/(60+rank) по формуле, фактически Qdrant отдаёт 1/(2+rank)).

**Решение:**
- crag реализуется как надстройка над hybrid: round1 в `crag.search` —
  `fusion.fuse` (dense+BM25+серверный RRF Qdrant), round2
  (expand_query для длинных / top_k для коротких) — тот же поиск, тоже
  через `fusion.fuse`. Прямой вызов `_dense_search` из crag убран.
- Триггер 2-го раунда — отдельный порог `crag.hybrid_threshold`
  (RRF-шкала top-1), не пересекающийся с `crag.threshold` (0.75,
  Cosine, остаётся для потенциального round1=dense). Дефолт `0.0` —
  2-й раунд выключен до калибровки: при `0.0` любой RRF-score ≥ 0
  проходит триггер, и crag ведёт себя как чистый hybrid (безопасный
  дефолт).
- Калибровка порога: прогон `python eval/run.py --name hybrid-calib`
  в режиме `SEARCH_MODE=hybrid`, из замера берётся распределение
  RRF-score top-1 ответов с `found`, порог ставится ниже p25 (только
  явные промахи). Калибровка 20.12.2026: p25 RRF top-1 = 0.5 (медиана
  0.5; 25 из 26 вопросов — 0.5, один — 0.8333); фактическая шкала
  Qdrant RRF — 1/(2+rank), ориентир 1/(60+rank) ≈ 0.0118 ей не
  соответствует.
- Диспетчер `retrieval.search` (ADR-015) не меняется: `SEARCH_MODE=crag`
  остаётся дефолтом, меняется только внутренняя реализация crag.
- Итоговое значение `crag.hybrid_threshold = 0.45` в
  `backend/config.yaml` — по решению владельца (см. «Итог замера»).

**Альтернативы:**
- A — наивный каскад hybrid → crag при пустом результате. Не выбрано:
  удваивает dense-проход (round1 crag = dense, гибрид уже включает
  dense), триггер «пусто» редко срабатывает (dense почти всегда что-то
  даёт), порог crag 0.75 — Cosine-шкала, несовместима с RRF.
- C — hybrid + expand-on-low-confidence без crag-обёртки (второй
  hybrid-поиск при низком score). Не выбрано: по сути эквивалент
  выбранного варианта B (два hybrid-поиска на падении: embed
  кешируется, Qdrant-запрос ×2), но без единой точки входа
  `crag.search` — теряется единое место триггера и логирования
  `queries` обоих раундов.

**Компромисс:** порог 2-го раунда живёт в RRF-шкале, отличной от
Cosine, и требует отдельной калибровки (`hybrid_threshold` ≠
`threshold`); до калибровки `crag.hybrid_threshold = 0.0` — crag
ведёт себя как чистый hybrid. Фактическая шкала RRF Qdrant
(1/(2+rank)) уже расчётной 1/(60+rank), из-за чего калибровка по
формуле невозможна — только по фактическому распределению замера.

**Итог замера (ToDo-17/05–06, 20.12.2026, `SEARCH_MODE=crag`):**
сравнение `eval_results/crag-hybrid.json` (порог 0.45) с эталонным
`crag` (dense round1, Cosine 0.75, `eval_results/crag.json`, 19.12.2026)
через `scripts/compare_eval.py`:
- correct 96 → 85 (−11), search 74 → 74 (0), seconds 9.5 → 7.8 (−1.7),
  tokens 6224 → 2863 (−3361);
- повторный прогон `crag-hybrid-rerun.json` построчно совпал с первым
  (85/74/7.9/2863) — деградация воспроизводима, не шум;
- прогон при пороге 0.25 (`crag-hybrid-025.json`): 85/74/8.0/2863 —
  идентично, 2-й раунд не сработал ни разу (RRF top-1 везде ≥ 0.5);
- потерянные ответы: Q9, Q11 (search 0.5, ok true→false), Q20 (ok
  true→false при search 1.0) — search-скоры не изменились, потеря —
  деградация генерации из-за иного контекста в промпте; упавших
  поисков нет; Q26 — HTTP 502 во всех прогонах, включая эталон crag
  (инфраструктурный сбой прокси на длинном промпте).
- **Вывод: каскад не помог / ухудшил** — correct −11 к crag при том же
  search 74; выигрыш только в цене (tokens −3361, seconds −1.7);
  2-й раунд по RRF-порогу на корпусе не срабатывает. Порог 0.45
  оставлен по решению владельца; **crag (dense round1) остаётся лучшим
  вариантом** (96/74) и включается установкой `crag.threshold = 0.75`
  при возврате round1=dense; `SEARCH_MODE=crag` (дефолт, ADR-015) не
  меняется.

**Итог замера ToDo-18 (round1=dense, round2=fusion, 20.12.2026,
`SEARCH_MODE=crag`):**

Решение ToDo-18 (пересмотр схемы после провала ToDo-17): round1 =
dense (Cosine, база 96), round2 = fusion (`fusion.fuse`: dense+BM25+
серверный RRF Qdrant) при low-confidence Cosine top-1 <
`crag.threshold` (0.75); `expand_query` для длинных сохраняется;
`crag.hybrid_threshold` (RRF-шкала, ToDo-17) убран. Гипотеза: BM25 в
round2 ловит точные термины (Q1/Q3/Q6), которые dense промахнул.

Замер `python eval/run.py --name crag-dense-hybrid` (26 вопросов,
`eval_results/crag-dense-hybrid.json`, локальный, некоммитимый) против
эталона `crag` (`eval_results/crag.json`) через
`scripts/compare_eval.py`:
- correct 96 → 96 (дельта 0), search 74 → 74 (0), seconds 9.5 → 9.4
  (−0.1), tokens 6224 → 6216 (−8);
- потерянных ответов нет, упавшего поиска нет — «Деградаций по
  вопросам нет», все 26 вопросов «ok: без изменений»;
- ожидаемый рост на Q1/Q3/Q6 не проявился (search 1.0/1.0/1.0 в обоих
  прогонах);
- Q26 — HTTP 502 в обоих прогонах (включая эталон crag.json) —
  инфраструктурный артефакт LLM-прокси на длинном контексте, не связан
  с правками;
- Q23–Q25 (отказные) — search=н/д в обоих прогонах.

**Вывод: каскад не помог поверх dense** — correct 96 == 96 и search
74 == 74 без роста; выгода только −0.1 с / −8 токенов (в пределах
шума). База crag-dense (96/74) сохранена (round1=dense), но BM25 в
round2 на корпусе роста не дал: `fusion.fuse` включает dense-prefetch
(`dense_limit=50`), поэтому выдача round2 неотличима от dense round2.
Оставшиеся ошибки — уверенные числовые промахи (Q4/Q5/Q7/Q15 search=0,
Q9/Q11 search=0.5), порог уверенности их не ловит по определению.

**Финальный статус:** тема каскада crag+hybrid закрыта. Оба варианта
провалены: ToDo-17 (round1=fusion) — 85, деградация 11 п.п.;
ToDo-18 (round2=fusion поверх dense) — 96 без изменений (BM25
неотличим от dense в round2). **crag (dense round1 + dense round2 +
expand_query для длинных, 96/74; после калибровки `crag.top_k=12`
в ToDo-20 и `crag.context_chunks=12` в ToDo-21/A — 8.4 с / 4024 токена) —
финальный лучший
вариант**; `SEARCH_MODE=crag` (дефолт, ADR-015) не меняется;
`crag.threshold` 0.75 (Cosine) — в `backend/config.yaml`, не env
(ADR-011).

**Итог ToDo-21 (2026-12-21, разделение `limit` и `context_chunks`):**
семантика `limit` зафиксирована как «число чанков в промпт» для всех
режимов (dense/hybrid/crag) — так же, как в контрактах `/ask` и
`/api/ask`. В `backend/retrieval/crag.py` добавлен
`crag_context_chunks(limit)`: чтение `crag.context_chunks` из
`backend/config.yaml` (секция `crag`), дефолт = `limit` (при
отсутствии/некорректном значении — `limit`); round2
(`dense.search(limit=crag_top_k())`) возвращает пул кандидатов
`crag.top_k`, но `SearchResult.found` усекается до
`crag_context_chunks(limit)` в обеих ветках (короткие и длинные
запросы). `SearchResult.queries` (`[query]` / `[query, expanded]`)
и round1 (`dense.search(limit=limit)`) не меняются. Дополнительно:
`SearchRequest.limit` default 5 → 8 — выравнивание дефолтов `/api/ask`
с `/ask` (`ge=1, le=50` сохранён): одинаковый `limit` → одинаковый
размер контекста и одинаковый round1 в любом режиме.

**Итог ToDo-21/A (21.12.2026):** при дефолте `context_chunks = limit = 8`
усечение режет round2 до 8 чанков — замер `crag-settings` дал
85/74/2896 (потеряны Q9/Q11/Q20, как при `top_k=8`): нужные чанки
stояли в хвосте 9..12 пула round2. Решение владельца — вариант A:
в `backend/config.yaml` задано `crag.context_chunks: 12` (под
`top_k=12`). Перезамеры на актуальном коде (21.12.2026) через
`scripts/compare_eval.py` к эталону `crag.json` (96/74/9.5/6224):
`crag-context-chunks.json` — 96/74/8.4/4024 (дельта correct 0,
search 0, tokens −2200); `crag-round2-dense.json` — 96/74/8.1/4048
(дельта 0, воспроизводимость round2=dense). Итог: 96/74 при ~4024
токенах (−35% к 6224); `crag.top_k=12` + `crag.context_chunks=12` —
финальная конфигурация crag.

**Код приведён к настоящему ADR (ToDo-19, 21.12.2026):** экспериментальный
код ToDo-18/01 (round2=`fusion.fuse`) в `backend/retrieval/crag.py` откачен —
round2 = `dense.search(query|expanded, limit=crag.top_k())`, как на момент
съёмки эталона `crag.json` (96/74). Мотивы: (1) `Found.score` после round2
стал RRF (~0.5–0.83) против Cosine round1 — журнал `logs/queries.jsonl`
неконсистентен, смешанная шкала (провал ToDo-17 с порогом 0.45 в RRF-шкале
уже показал опасность); (2) round2=fusion тянул зависимость crag от payload
TEXT-индекса на `content` (`ensure_payload_index`) — теперь она остаётся
только в `SEARCH_MODE=hybrid`; (3) `fusion.fuse` остаётся в
`backend/retrieval/fusion.py` для `hybrid` (ADR-015), не удаляется.
`crag.hybrid_threshold` в `config.yaml` не восстанавливается (убран в
ToDo-18/02). Воспроизводимость финала подтверждена перезамером
`crag-round2-dense` (ToDo-19/04, 21.12.2026): 96/74/8.1/4048, дельта 0
по всем 26 вопросам к эталону `crag.json` (correct 96, search 74).

**Итог калибровки `crag.top_k` (ToDo-20, 21.12.2026, round2=dense):**
размер round2 для коротких запросов откалиброван замером {8, 12, 16}
против эталона top_k=20 (`eval_results/crag.json`, 96/74/9.5/6224),
сравнение через `scripts/compare_eval.py`:
{8: 85/74/8.4/2865 — потеряны ровно Q9/Q11/Q20 (round2 ≈ round1),
гипотеза добора чанков 9..20 подтверждена; 12: 96/74/7.7/3998 —
деградаций нет, tokens −2226 (−36%); 16: 92/74/9.6/5244 — Q25
стабильно HTTP 502 в двух прогонах, кандидат отпал}.
**Финал: `crag.top_k = 12`** — минимальное значение с correct ≥ 96
и search ≥ 74: Q9/Q11/Q20 удерживаются уже в топ-12 round2, добор
чанков 13..20 качество не меняет. Значение
зафиксировано в `backend/config.yaml` (секция `crag`, не env —
ADR-011); остальные параметры crag (`threshold` 0.75, Cosine) и
`SEARCH_MODE=crag` (ADR-015) не меняются. При действующем
`context_chunks=12` (ToDo-21/A) итоговые числа финала — 96/74/8.4/4024
(см. «Итог ToDo-21/A» выше).

**Альтернативы ToDo-18:**
- D3 — dense → expand+hybrid round2 (LLM-расширение + hybrid в каждом
  2-м раунде): дороже по токенам и латентности, без гарантии роста
  поверх D1; follow-up при выигрыше D1 — не актуален (D1 роста не дал).
- D4 — hybrid round1, dense round2 (инверсия): round1=hybrid = 85,
  2-й раунд только на промахах; близко к провалу ToDo-17
  (round1=fusion, 85) — не выбрано.

**Решение принято 2026-12-20** (обновлено 2026-12-21: финальное
решение владельца — тема каскада закрыта, crag-dense — финальный
лучший; код приведён к ADR в ToDo-19 — round2 = `dense.search`;
калибровка ToDo-20 — `crag.top_k = 12`; ToDo-21/A — `context_chunks: 12`
в `config.yaml`, финал 96/74/8.4/4024).
