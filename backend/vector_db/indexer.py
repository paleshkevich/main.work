"""Индексатор: парсер -> Ollama (эмбеддинги) -> Qdrant (ADR-005).

Каноничный пайплайн ADR-005: Парсер -> Backend -> Ollama -> Backend -> Qdrant.
Директория документов (`/data/docs`) монтируется read-only (ADR-006/ADR-008):
здесь только `os.walk`, `open(..., "r")` и `hashlib` — никаких записей.

Имена моделей и подключения берутся из `backend/config.yaml` через
`settings.load_settings()`, без хардкода в коде.

Инкрементальность: перед обходом каталога одним пагинированным scroll
строится снапшот коллекции (metadata.path -> file_hash + id точек); дальше
хеши сравниваются локально, без обращений к Qdrant в цикле по файлам:
- совпал     -> файл пропускается (skipped);
- изменился  -> точки файла удаляются одним delete по списку id,
               новые чанки пишутся батч-апсертами;
- файл пропал из каталога -> его точки удаляются
               (снапшот-пути минус пройденные пути).

Ключи снапшота, id точек и `metadata.path` — пути относительно корня
индексации с POSIX-слэшами (`01_obzor/glossariy.md`): точка не зависит от
корня монтирования. Обходятся файлы с расширениями из `SUPPORTED_SUFFIXES`
(регистр не важен); старые точки с абсолютными путями мигрируются обычным
инкрементальным циклом (удаляются как «пропавшие файлы», пишутся новые).
"""

import hashlib
import os
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import requests
from parser.chunker import chunk_file
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    Fusion,
    FusionQuery,
    MatchText,
    MatchValue,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    Prefetch,
    VectorParams,
)
from settings import load_settings

# --- Константы пайплайна ---------------------------------------------------

EMBED_BATCH_SIZE = 32
EMBED_MAX_RETRIES = 3
UPSERT_BATCH_SIZE = 128
SCROLL_PAGE_SIZE = 256
# Обход каталога: индексируются все поддерживаемые форматы чанкера (ToDo-03);
# расширения сравниваются в нижнем регистре.
SUPPORTED_SUFFIXES = {".md", ".txt", ".csv", ".json", ".yaml", ".yml"}


class EmbeddingError(Exception):
    """Ошибка получения эмбеддингов от Ollama (API маппит в HTTP 502)."""


@dataclass
class IndexReport:
    """Итог инкрементальной индексации каталога."""

    indexed_files: int = 0
    skipped_files: int = 0
    deleted_files: int = 0
    chunks: int = 0
    errors: List[str] = field(default_factory=list)


@dataclass
class FileState:
    """Состояние файла в коллекции на момент снапшота.

    `file_hash` — metadata.file_hash его точек (у всех точек файла он
    совпадает: точки пишутся атомарно одним upsert); `point_ids` — id точек
    файла для батч-удаления без повторного scroll.
    """

    file_hash: Optional[str]
    point_ids: List[str] = field(default_factory=list)


# --- Ленивые клиенты (без сетевых вызовов на уровне модуля) ----------------

_client: Optional[QdrantClient] = None


def _get_client() -> QdrantClient:
    """Ленивый Qdrant-клиент из настроек; тесты подменяют через monkeypatch."""
    global _client
    if _client is None:
        s = _get_settings()
        _client = QdrantClient(host=s.qdrant.host, port=s.qdrant.port)
    return _client


def _get_settings():
    """Настройки из config.yaml; вызывается лениво, чтобы тесты могли мокать."""
    return load_settings()


def _reset_client() -> None:
    """Сбросить закешированный клиент (для тестов и смены конфигурации)."""
    global _client
    _client = None


def _path_filter(path: str) -> Filter:
    """Фильтр точек Qdrant по пути файла в payload.metadata.path."""
    return Filter(
        must=[FieldCondition(key="metadata.path", match=MatchValue(value=path))]
    )


# --- Коллекция ---------------------------------------------------------------


def ensure_payload_index() -> None:
    """Создать payload TEXT-индекс на `content` (BM25), если его ещё нет.

    Идемпотентно: перед созданием проверяется `payload_schema` коллекции
    (ToDo-13/05: BM25 через payload TEXT index, не Named Sparse Vectors —
    ADR-002). Вызывается из `ensure_collection` best-effort (try/except):
    тестовые фейки Qdrant этот метод не реализуют.
    """
    client = _get_client()
    s = _get_settings()
    info = client.get_collection(collection_name=s.qdrant.collection)
    schema = getattr(info, "payload_schema", None) or {}
    if "content" in schema:
        return
    client.create_payload_index(
        collection_name=s.qdrant.collection,
        field_name="content",
        field_schema=PayloadSchemaType.TEXT,
    )


def ensure_collection() -> None:
    """Создать коллекцию (размерность из qdrant.vector_size / Cosine), если её нет.

    Если коллекция существует, но фактическая размерность векторов в Qdrant
    не совпадает с `qdrant.vector_size` (например, смена модели эмбеддингов,
    ToDo-13/09: 768 -> 1024), коллекция пересоздаётся: drop/create. После
    drop инкрементальный цикл `index_directory` (ADR-013) сам перезаливает
    корпус — отдельный шаг миграции не нужен. Сравнение — через
    `client.get_collection(...).config.params.vectors`, который может быть
    как `VectorParams` (плоская схема), так и `Dict[str, VectorParams]`
    (Named Vectors; пока не используется — см. ADR-002, ToDo-13/05).

    После ветки create/проверки размерности — best-effort создание payload
    TEXT-индекса на `content` (BM25, ToDo-13/05): и для новой, и для
    существующей коллекции.
    """
    client = _get_client()
    s = _get_settings()
    if not client.collection_exists(collection_name=s.qdrant.collection):
        client.create_collection(
            collection_name=s.qdrant.collection,
            vectors_config=VectorParams(
                size=s.qdrant.vector_size, distance=Distance.COSINE
            ),
        )
    else:
        vectors = client.get_collection(
            collection_name=s.qdrant.collection
        ).config.params.vectors
        if isinstance(vectors, dict):
            # Named Vectors: совпадение, если хотя бы один вектор нужной размерности.
            sizes = {params.size for params in vectors.values()}
        elif vectors is not None:
            sizes = {vectors.size}
        else:
            sizes = set()  # коллекция без векторной схемы — считаем несовпадением
        if s.qdrant.vector_size not in sizes:
            client.delete_collection(collection_name=s.qdrant.collection)
            client.create_collection(
                collection_name=s.qdrant.collection,
                vectors_config=VectorParams(
                    size=s.qdrant.vector_size, distance=Distance.COSINE
                ),
            )

    try:
        ensure_payload_index()
    except Exception:
        # best-effort: FakeClient в test_indexer.py не реализует
        # create_payload_index/payload_schema
        pass


# --- Эмбеддинги --------------------------------------------------------------


def embed(texts: List[str]) -> List[List[float]]:
    """Эмбеддинги через Ollama `/api/embed`: батчи по 32, до 3 ретраев.

    Модель берётся из настроек (`ollama.model`), не хардкодится.
    После трёх неудачных попыток батча поднимается последнее исключение
    (`requests.RequestException` или `EmbeddingError`), которое API
    превращает в HTTP 502.
    """
    if not texts:
        return []

    s = _get_settings()
    url = f"{s.ollama.base_url}/api/embed"  # base_url уже содержит порт
    vectors: List[List[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        vectors.extend(_embed_batch(url, s.ollama.model, batch))
    return vectors


def _embed_batch(url: str, model: str, batch: List[str]) -> List[List[float]]:
    """Один батч с ретраями; возвращает список векторов в порядке входа."""
    last_exc: Optional[Exception] = None
    for _ in range(EMBED_MAX_RETRIES):
        try:
            response = requests.post(
                url,
                json={"model": model, "input": batch},
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
            batch_vectors = data.get("embeddings")
            if not isinstance(batch_vectors, list) or len(batch_vectors) != len(batch):
                last_exc = EmbeddingError(
                    f"Ollama вернула некорректный ответ /api/embed: {data!r}"
                )
                continue
            return batch_vectors
        except requests.exceptions.RequestException as exc:
            last_exc = exc
    if isinstance(last_exc, requests.exceptions.RequestException):
        raise EmbeddingError(
            f"Ollama недоступна после {EMBED_MAX_RETRIES} попыток: {last_exc}"
        ) from last_exc
    raise last_exc  # type: ignore[misc]


# --- Вспомогательное ---------------------------------------------------------


def _file_hash(path: str) -> str:
    """sha256 содержимого файла (файлы /data/docs только читаются)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _existing_points(client: QdrantClient, collection: str, path: str):
    """Все точки файла в Qdrant (id + metadata.file_hash) через scroll с пагинацией."""
    points = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=collection,
            scroll_filter=_path_filter(path),
            limit=256,
            offset=offset,
        )
        points.extend(batch)
        if offset is None:
            break
    return points


def _upsert_chunks(
    client: QdrantClient,
    collection: str,
    rel: str,
    abs_path: str,
    file_hash: str,
    text: str,
) -> int:
    """Чанкование -> эмбеддинги -> upsert точек батчами по UPSERT_BATCH_SIZE.

    `rel` — путь относительно корня индексации с POSIX-слэшами: он попадает в
    `metadata.path` и в основу id точки (`rel#chunk_idx`), поэтому id не зависят
    от корня монтирования. `abs_path` — только чтение файла (выбор стратегии
    чанкера по расширению). Возвращает число записанных чанков.
    """
    chunks = chunk_file(abs_path, text)
    if not chunks:
        return 0
    vectors = embed([c["content"] for c in chunks])
    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{rel}#{c['chunk_idx']}")),
            vector=vector,
            payload={
                "content": c["content"],
                "metadata": {
                    "path": rel,
                    "header": c["header"],
                    "chunk_idx": c["chunk_idx"],
                    "file_hash": file_hash,
                },
                "embedding": vector,
            },
        )
        for c, vector in zip(chunks, vectors)
    ]
    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        client.upsert(
            collection_name=collection,
            points=points[start : start + UPSERT_BATCH_SIZE],
        )
    return len(points)


# --- Публичные операции ------------------------------------------------------


def index_directory(root: str) -> IndexReport:
    """Инкрементальная индексация каталога поддерживаемых файлов.

    Однопроходная схема: перед циклом по файлам один пагинированный scroll
    собирает снапшот коллекции (metadata.path -> file_hash + id точек), дальше
    все сравнения локальны:
    - совпал sha256 -> пропуск;
    - изменился     -> точки файла удаляются одним delete по списку id,
                       новые чанки пишутся батч-апсертами;
    - файл пропал   -> его точки удаляются (снапшот-пути минус пройденные).

    Ключи снапшота и `metadata.path` — относительные POSIX-пути от `root`;
    обходятся файлы с расширениями из `SUPPORTED_SUFFIXES` (регистронезависимо).
    """
    ensure_collection()
    client = _get_client()
    s = _get_settings()
    collection = s.qdrant.collection
    report = IndexReport()

    # 1. Снапшот коллекции: один scroll-цикл вместо N точечных запросов.
    # Ключи снапшота — те же rel-пути, что пишутся в metadata.path, поэтому
    # сравнение seen_paths (rel) со снапшотом согласовано.
    snapshot = _collection_snapshot(client, collection)

    seen_paths = set()
    files = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in sorted(filenames):
            if name.lower().endswith(tuple(SUPPORTED_SUFFIXES)):
                files.append(os.path.join(dirpath, name))

    for abs_path in files:
        rel = os.path.relpath(abs_path, root).replace(os.sep, "/")
        seen_paths.add(rel)
        try:
            text = open(abs_path, "r", encoding="utf-8").read()
            file_hash = _file_hash(abs_path)
        except (OSError, UnicodeDecodeError) as exc:
            report.errors.append(f"{abs_path}: {exc}")
            continue

        state = snapshot.get(rel)
        if state is not None and state.file_hash == file_hash:
            report.skipped_files += 1
            continue  # без обращений к Qdrant

        if state is not None and state.point_ids:
            # Изменился: удаляем все старые точки файла одним вызовом delete.
            client.delete(
                collection_name=collection,
                points_selector=PointIdsList(points=state.point_ids),
            )

        try:
            report.chunks += _upsert_chunks(
                client, collection, rel, abs_path, file_hash, text
            )
        except (EmbeddingError, requests.exceptions.RequestException) as exc:
            report.errors.append(f"{abs_path}: {exc}")
            continue
        report.indexed_files += 1

    # 4. Пропавшие файлы: сравнение множеств (снапшот-пути минус пройденные).
    # Старые точки с абсолютными metadata.path не совпадут с rel-ключами —
    # удалятся как «пропавшие», новые запишутся (авто-миграция без спецкода).
    stored_paths = set(snapshot)
    for stale_path in sorted(stored_paths - seen_paths):
        client.delete(
            collection_name=collection,
            points_selector=PointIdsList(points=snapshot[stale_path].point_ids),
        )
        report.deleted_files += 1

    return report


def _collection_snapshot(client: QdrantClient, collection: str) -> Dict[str, FileState]:
    """metadata.path -> FileState(file_hash, point_ids) одним scroll-циклом.

    Вектор не читается, payload выборочный (`metadata`), чтобы не тянуть
    `embedding` (payload-схема ADR-002 не меняется). Ключи — значения
    `metadata.path` как записаны в payload (после ToDo-04 — rel-пути;
    точки с абсолютными путями удаляются при первом прогоне как «пропавшие»).
    """
    snapshot: Dict[str, FileState] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            limit=SCROLL_PAGE_SIZE,
            offset=offset,
            with_payload=["metadata"],
            with_vectors=False,
        )
        for p in points:
            payload = p.payload if isinstance(p.payload, dict) else {}
            meta = payload.get("metadata", {})
            if not isinstance(meta, dict):
                meta = {}
            stored_path = meta.get("path")
            if not stored_path:
                continue
            state = snapshot.setdefault(stored_path, FileState(file_hash=None))
            state.point_ids.append(p.id)
            file_hash = meta.get("file_hash")
            if state.file_hash is None and file_hash:
                state.file_hash = file_hash
        if offset is None:
            break
    return snapshot


def delete_file(path: str) -> int:
    """Удалить все точки файла (metadata.path == path). Возвращает число удалённых."""
    client = _get_client()
    s = _get_settings()
    old_points = _existing_points(client, s.qdrant.collection, path)
    if not old_points:
        return 0
    client.delete(
        collection_name=s.qdrant.collection,
        points_selector=FilterSelector(filter=_path_filter(path)),
    )
    return len(old_points)


def search(vector: List[float], limit: int = 5):
    """Векторный поиск по коллекции: query_points -> список points."""
    client = _get_client()
    s = _get_settings()
    response = client.query_points(
        collection_name=s.qdrant.collection,
        query=vector,
        limit=limit,
    )
    return response.points


def search_hybrid(
    dense_vector: List[float],
    query_text: str,
    dense_limit: int = 50,
    bm25_limit: int = 50,
):
    """Гибридный dense+BM25 поиск через серверный RRF (ToDo-13/05).

    Два prefetch без `using` (плоская схема векторов, ADR-002):
    - dense: вектор bge-m3, top `dense_limit`;
    - BM25: точный матч слов запроса в payload-поле `content` через
      FieldCondition(key="content", match=MatchText(...)), top `bm25_limit`
      (требует payload TEXT-индекс на `content` — `ensure_payload_index`).
    Слияние — серверный Reciprocal Rank Fusion (`query=FusionQuery(
    fusion=Fusion.RRF)`, k=60 — дефолт Qdrant); точки возвращаются уже
    отсортированными по RRF-score. Сигнатура `search` и контракт
    `query_points` для dense-поиска не меняются.
    """
    client = _get_client()
    s = _get_settings()
    dense_prefetch = Prefetch(query=dense_vector, limit=dense_limit)
    bm25_prefetch = Prefetch(
        filter=Filter(
            must=[
                FieldCondition(key="content", match=MatchText(text=query_text))
            ]
        ),
        limit=bm25_limit,
    )
    response = client.query_points(
        collection_name=s.qdrant.collection,
        prefetch=[dense_prefetch, bm25_prefetch],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=dense_limit + bm25_limit,
    )
    return response.points
