"""Замер инференса BGE-M3 (ToDo-13/04) — техническая проверка feasibility.

Готовит решение по размещению инференса для ToDo-13/05 (hybrid: BGE-M3
dense(1024)+sparse + RRF в Qdrant, ADR-011): время на чанк и оценка полного
времени индексации корпуса `docs/` в бюджет <8 мин по ТЗ.

Запуск из корня репозитория:

    python scripts/bench_embed.py            # обе модели
    python scripts/bench_embed.py --ollama   # только Ollama /api/embed

Методика:
- чанки — тот же парсер, что в пайплайне (`backend/parser/chunker.py`);
- вариант FlagEmbedding (CPU): `FlagEmbedding.BGEM3FlagModel.encode` — если
  пакет не установлен, установить `pip install -U FlagEmbedding` (модель
  BAAI/bge-m3 скачивается из HF при первом запуске, ~2.3 ГБ);
- вариант Ollama dense: локальный `bge-m3:latest` через `/api/embed`
  (ADR-003: Ollama на хосте, без контейнера) и текущий `nomic-v1.5-f16`
  для сопоставления с базой.

Принты: время/чанк (мс), throughput (чанк/с), число чанков корпуса и
экстраполяция на полную индексацию с вердиктом по бюджету <8 мин.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

# Импорт чанкера из репозитория (стиль как в backend/tests: sys.path вручную).
BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from parser.chunker import MAX_CHUNK_SIZE, chunk_file  # noqa: E402

# Корпус ТЗ: docs/ в корне репозитория (в контейнере — /data/docs, ADR-008).
DOCS_DIR = BACKEND_DIR.parent / "docs"

# Хост Ollama для bench с хост-машины (ADR-003: Ollama вне Docker, не в compose).
OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"

# Бюджет индексации по ТЗ: <8 минут.
BUDGET_SECONDS = 8 * 60

# Целевой кандидат (ADR-011) и текущая модель базы (backend/config.yaml).
BGE_M3_OLLAMA = "bge-m3:latest"
NOMIC_OLLAMA = "nomic-v1.5-f16:latest"

# Число чанков в замере по умолчанию (ToDo-13/04: ~100 чанков корпуса docs/).
DEFAULT_N = 100


def collect_chunks(n: int) -> List[str]:
    """Прочитать MD-файлы docs/ и вернуть первые n непустых чанков чанкера.

    Файлы только читаются (ADR-006/ADR-008, read-only); ничего не пишем.
    """
    chunks: List[str] = []
    if not DOCS_DIR.is_dir():
        print(f"docs/ не найден: {DOCS_DIR}", file=sys.stderr)
        raise SystemExit(1)
    for path in sorted(DOCS_DIR.rglob("*.md")):
        if len(chunks) >= n:
            break
        text = path.read_text(encoding="utf-8", errors="replace")
        for chunk in chunk_file(str(path), text):
            content = str(chunk.get("content", ""))
            if content:
                chunks.append(content)
                if len(chunks) >= n:
                    break
    return chunks


def corpus_chunks() -> List[str]:
    """Все непустые чанки корпуса docs/ (тот же chunker, что в пайплайне)."""
    chunks: List[str] = []
    for path in sorted(DOCS_DIR.rglob("*.md")):
        text = path.read_text(encoding="utf-8", errors="replace")
        chunks.extend(
            str(c["content"]) for c in chunk_file(str(path), text) if c.get("content")
        )
    return chunks


def embed_ollama(model: str, chunks: List[str]) -> Optional[int]:
    """Ollama /api/embed (dense, батч одним запросом); dim векторов или None.

    Сеть/модель недоступны — не падаем, возвращаем None (вариант пропущен).
    """
    import requests

    try:
        resp = requests.post(
            OLLAMA_EMBED_URL, json={"model": model, "input": chunks}, timeout=600
        )
        resp.raise_for_status()
        embeds = resp.json().get("embeddings") or []
    except (requests.RequestException, ValueError) as exc:
        print(f"Ollama {model}: недоступна ({exc})", file=sys.stderr)
        return None
    if len(embeds) != len(chunks):
        print(
            f"Ollama {model}: векторов {len(embeds)} из {len(chunks)} — пропуск",
            file=sys.stderr,
        )
        return None
    return len(embeds[0]) if embeds else None


def bench_flagembedding(chunks: List[str]) -> Optional[float]:
    """Замер FlagEmbedding.BGEM3FlagModel (CPU) на чанках; сек или None.

    Первый запуск скачивает BAAI/bge-m3 из HF (локальный инференс, ADR-001).
    """
    try:
        from FlagEmbedding import BGEM3FlagModel
    except ImportError as exc:
        print(f"FlagEmbedding не установлен ({exc}) — пропуск", file=sys.stderr)
        return None
    print("FlagEmbedding BGEM3FlagModel: загрузка BAAI/bge-m3 (CPU)...")
    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False, devices="cpu")
    t0 = time.perf_counter()
    model.encode(
        chunks,
        batch_size=4,
        max_length=8192,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    return time.perf_counter() - t0


def bench_ollama(model: str, chunks: List[str]) -> Optional[float]:
    """Замер Ollama /api/embed после прогрева; сек или None (недоступна)."""
    # Прогрев: загрузка модели в память Ollama не входит в замер инференса.
    if embed_ollama(model, chunks[:1]) is None:
        return None
    t0 = time.perf_counter()
    dim = embed_ollama(model, chunks)
    elapsed = time.perf_counter() - t0
    if dim is None:
        return None
    avg_len = sum(len(c) for c in chunks) / len(chunks) if chunks else 0.0
    report(f"Ollama {model}", elapsed / len(chunks), len(chunks), dim, avg_len)
    return elapsed


def report(label: str, per_chunk: float, n: int, dim: Optional[int], avg_len: float) -> None:
    """Печать: время/чанк (мс), throughput, оценка полной индексации."""
    total = len(corpus_chunks())
    total_est = per_chunk * total
    fits = "OK" if total_est < BUDGET_SECONDS else "ПРЕВЫШЕН"
    print(
        f"\n=== {label} ===\n"
        f"время/чанк: {per_chunk * 1000:.1f} мс\n"
        f"throughput: {1.0 / per_chunk:.1f} чанк/с\n"
        f"длина чанка (средняя по замеру): {avg_len:.0f} симв "
        f"(лимит чанкера {MAX_CHUNK_SIZE})\n"
        f"чанков в корпусе docs/: {total}\n"
        f"оценка полной индексации: {total_est / 60:.1f} мин "
        f"(бюджет 8 мин: {fits})\n"
        f"размерность вектора: {dim}\n"
    )


def main() -> int:
    argp = argparse.ArgumentParser(description="Bench BGE-M3 (ToDo-13/04)")
    argp.add_argument("--n", type=int, default=DEFAULT_N, help="кол-во чанков")
    argp.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Ollama-модели; по умолчанию bge-m3:latest + nomic-v1.5-f16:latest",
    )
    argp.add_argument(
        "--ollama-only",
        action="store_true",
        help="пропустить FlagEmbedding (если пакет не установлен)",
    )
    argp.add_argument(
        "--smoke",
        action="store_true",
        help="самопроверка на 4 чанках (не для замера)",
    )
    args = argp.parse_args()

    n = 4 if args.smoke else args.n
    chunks = collect_chunks(n)
    if not chunks:
        print("docs/ пуст — замер невозможен", file=sys.stderr)
        return 1
    if len(chunks) < n:
        print(
            f"Внимание: в docs/ только {len(chunks)} чанков (< {n})", file=sys.stderr
        )
    print(f"Замер на {len(chunks)} чанках из docs/ ...")

    # Вариант 1 (основной по 04): FlagEmbedding (CPU).
    if not args.ollama_only:
        elapsed = bench_flagembedding(chunks)
        if elapsed is not None:
            avg_len = sum(len(c) for c in chunks) / len(chunks)
            report(
                "FlagEmbedding BGEM3FlagModel (CPU)",
                elapsed / len(chunks), len(chunks), 1024, avg_len,
            )
        else:
            print("FlagEmbedding: пропущен (пакет не установлен)")

    # Вариант 2: Ollama dense — bge-m3 (1024d) + текущая nomic (768d).
    models = args.models if args.models is not None else [BGE_M3_OLLAMA, NOMIC_OLLAMA]
    for name in models:
        bench_ollama(name, chunks)

    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
