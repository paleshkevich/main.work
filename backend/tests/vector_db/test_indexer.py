"""Тесты индексатора backend/vector_db/indexer.py (Шаг 5: Индексатор).

Запуск из корня репозитория: python -m pytest backend/tests/vector_db -v

Qdrant и Ollama мокаются: qdrant_client.QdrantClient и requests.post.
"""
import hashlib
import os
import sys
import uuid
from types import SimpleNamespace
from typing import Dict, List, Optional

import pytest
from qdrant_client.models import Distance, VectorParams

BACKEND_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import vector_db.indexer as indexer  # noqa: E402
from vector_db.indexer import (  # noqa: E402
    SUPPORTED_SUFFIXES,
    EmbeddingError,
    IndexReport,
    delete_file,
    embed,
    ensure_collection,
    index_directory,
    search,
)

VECTOR = [0.1] * 768


def _rid(rel: str, idx: int) -> str:
    """Id точки по контракту ToDo-04: uuid5(NAMESPACE_URL, f"{rel}#{idx}")."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{rel}#{idx}"))


@pytest.fixture(autouse=True)
def real_config(monkeypatch):
    """CONFIG_PATH -> backend/config.yaml репозитория (по умолчанию /app, только в контейнере).

    После подмены CONFIG_PATH сбрасываем кэш настроек, чтобы load_settings()
    прочитала свежий путь (иначе вернулись бы настройки предыдущего теста).
    """
    import settings

    monkeypatch.setattr(
        settings, "CONFIG_PATH", os.path.join(BACKEND_DIR, "config.yaml")
    )
    settings.reset_settings_cache()
    yield
    settings.reset_settings_cache()


# --- Мок Qdrant --------------------------------------------------------------


class FakePoint:
    def __init__(self, pid, payload):
        self.id = pid
        self.payload = payload


class FakeQueryResponse:
    def __init__(self, points):
        self.points = points


class FakeClient:
    """In-memory Qdrant: upsert/scroll/delete/query_points по FilterSelector."""

    def __init__(self, existing: bool = True, scroll_page_size: Optional[int] = None):
        self.collection_exists_value = existing
        self.collections: List[str] = ["docs"] if existing else []
        self.points: Dict[str, FakePoint] = {}
        self.create_collection_calls = 0
        self.delete_collection_calls = 0
        # Фактическая схема векторов коллекции (get_collection().config.params.vectors):
        # "default" — размерность из конфига (совпадение, резолвится лениво в
        # get_collection, чтобы не греть кэш настроек до начала теста);
        # для тестов несовпадения подменяется вручную.
        self.vectors = "default" if existing else None
        self.upsert_calls: List[list] = []
        self.delete_filters: List[str] = []
        self.delete_ids: List[List[str]] = []
        self.query_calls = 0
        # Пагинация scroll: размер части (None — отдать всё одним батчем по limit).
        self.scroll_page_size = scroll_page_size
        self.scroll_calls = 0
        self.scroll_offsets: List[Optional[int]] = []

    # --- Qdrant API ---
    def collection_exists(self, collection_name):
        return collection_name in self.collections

    def create_collection(self, collection_name, vectors_config):
        self.create_collection_calls += 1
        self.collections.append(collection_name)
        if isinstance(vectors_config, VectorParams):
            self.vectors = vectors_config

    def get_collection(self, collection_name):
        """Минимальный мок ответа get_collection().config.params.vectors."""
        if self.vectors == "default":
            self.vectors = VectorParams(
                size=indexer._get_settings().qdrant.vector_size,
                distance=Distance.COSINE,
            )
        return SimpleNamespace(
            config=SimpleNamespace(params=SimpleNamespace(vectors=self.vectors))
        )

    def delete_collection(self, collection_name):
        self.delete_collection_calls += 1
        self.collections = [c for c in self.collections if c != collection_name]
        self.points.clear()

    def upsert(self, collection_name, points):
        self.upsert_calls.append(points)
        for p in points:
            self.points[p.id] = p

    def delete(self, collection_name, points_selector):
        if hasattr(points_selector, "filter"):
            # FilterSelector: удаляем по фильтру metadata.path.
            matched = self._match(points_selector.filter)
            self.delete_filters.append(
                points_selector.filter.must[0].match.value
            )
        else:
            # PointIdsSelector: удаляем по явному списку id.
            matched = list(points_selector.points)
            self.delete_ids.append(sorted(matched))
        for pid in matched:
            self.points.pop(pid, None)

    def scroll(
        self,
        collection_name,
        scroll_filter=None,
        limit=None,
        offset=None,
        with_payload=True,
        with_vectors=False,
    ):
        self.scroll_calls += 1
        if scroll_filter is None:
            pts = list(self.points.values())
        else:
            keep = set(self._match(scroll_filter))
            pts = [p for p in self.points.values() if p.id in keep]
        page_size = (
            self.scroll_page_size if self.scroll_page_size is not None else limit
        )
        if page_size is None:
            self.scroll_offsets.append(None)
            return pts, None
        start = 0 if offset is None else offset
        batch = pts[start : start + page_size]
        next_offset = start + page_size if start + page_size < len(pts) else None
        self.scroll_offsets.append(next_offset)
        return batch, next_offset

    def query_points(self, collection_name, query, limit):
        self.query_calls += 1
        return FakeQueryResponse(list(self.points.values())[:limit])

    def _match(self, f):
        cond = f.must[0]
        key = cond.key
        value = cond.match.value
        out = []
        for p in self.points.values():
            node = p.payload
            ok = True
            for part in key.split("."):
                if not isinstance(node, dict) or part not in node:
                    ok = False
                    break
                node = node[part]
            if ok and node == value:
                out.append(p.id)
        return out

    # --- helpers для тестов ---
    def add_file_points(self, path: str, file_hash: str, n: int = 1):
        for i in range(n):
            pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{path}#{i}"))
            self.points[pid] = FakePoint(
                pid,
                {
                    "content": f"old content {i}",
                    "metadata": {
                        "path": path,
                        "header": "old",
                        "chunk_idx": i,
                        "file_hash": file_hash,
                    },
                    "embedding": VECTOR,
                },
            )


# --- Мок Ollama --------------------------------------------------------------


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests as _r

            raise _r.exceptions.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class OllamaMock:
    """Подменяет requests.post; считает вызовы и проверяет тело запроса."""

    def __init__(self, fail_times: int = 0, payload=None):
        self.calls: List[dict] = []
        self.fail_times = fail_times
        self.payload = payload or {"embeddings": []}

    def __call__(self, url, json=None, timeout=None):
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        if self.calls.__len__() <= self.fail_times:
            import requests as _r

            raise _r.exceptions.ConnectionError("mock connection error")
        batch = json["input"]
        return FakeResponse({"embeddings": [VECTOR[:] for _ in batch]})


# --- Фикстуры -----------------------------------------------------------------


@pytest.fixture
def fake_client(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(indexer, "_get_client", lambda: client)
    return client


@pytest.fixture
def ollama(monkeypatch):
    mock = OllamaMock()
    monkeypatch.setattr(indexer.requests, "post", mock)
    return mock


@pytest.fixture
def docs_dir(tmp_path):
    """Дерево документов (ToDo-04): md + txt + csv + json + yaml + неподдерживаемый.

    a.md — 2 чанка, b.md — 1, notes.txt — 1, table.csv — 2 (смена значения
    первого столбца), config.json — 1, config.yaml — 2, sub/c.md — 1,
    sub/deep.csv — 1; virus.exe — не индексируется. Итого 8 файлов, 11 чанков.
    """
    d = tmp_path / "md"
    d.mkdir()
    (d / "a.md").write_text("# A\n\nСодержимое A.\n\n## A2\n\nЕщё A.\n", "utf-8")
    (d / "b.md").write_text("# B\n\nСодержимое B.\n", "utf-8")
    (d / "notes.txt").write_text("[Intro]\n\nТекстовые заметки.\n", "utf-8")
    (d / "table.csv").write_text(
        "# Комментарий таблицы\nyear,value\n2024,10\n2025,20\n", "utf-8"
    )
    (d / "config.json").write_text('{"site": {"dome": "Главный корпус"}}', "utf-8")
    (d / "config.yaml").write_text("version: 2\nedition:\n  - name: beta\n", "utf-8")
    (d / "virus.exe").write_text("binary", "utf-8")
    sub = d / "sub"
    sub.mkdir()
    (sub / "c.md").write_text("# C\n\nСодержимое C.\n", "utf-8")
    (sub / "deep.csv").write_text("k,v\nx,1\n", "utf-8")
    return d


# rel-пути файлов фикстуры docs_dir (POSIX-слэши, относительно корня обхода).
DOCS_DIR_FILES = {
    "a.md",
    "b.md",
    "notes.txt",
    "table.csv",
    "config.json",
    "config.yaml",
    "sub/c.md",
    "sub/deep.csv",
}
DOCS_DIR_CHUNKS = 11  # 2 + 1 + 1 + 2 + 1 + 2 + 1 + 1


# --- 1. ensure_collection: 768 / Cosine, повторный вызов — no-op ---------------


def test_ensure_collection_creates_from_config_cosine(monkeypatch):
    created = {}

    class C:
        def collection_exists(self, collection_name):
            return False

        def create_collection(self, collection_name, vectors_config):
            created["name"] = collection_name
            created["vc"] = vectors_config

    monkeypatch.setattr(indexer, "_get_client", lambda: C())
    ensure_collection()
    assert created["name"] == "docs"
    expected_size = indexer._get_settings().qdrant.vector_size
    assert created["vc"].size == expected_size
    assert created["vc"].distance.value == "Cosine"


def test_ensure_collection_second_call_is_noop(monkeypatch):
    client = FakeClient(existing=False)
    monkeypatch.setattr(indexer, "_get_client", lambda: client)
    ensure_collection()
    assert client.create_collection_calls == 1
    ensure_collection()
    assert client.create_collection_calls == 1  # второй вызов ничего не меняет


def test_ensure_collection_noop_when_size_matches(monkeypatch):
    """Размерность коллекции в Qdrant == qdrant.vector_size -> никаких изменений."""
    client = FakeClient(existing=True)
    monkeypatch.setattr(indexer, "_get_client", lambda: client)
    ensure_collection()
    assert client.create_collection_calls == 0
    assert client.delete_collection_calls == 0


def test_ensure_collection_drop_create_on_size_mismatch(monkeypatch):
    """Коллекция 768d при vector_size 1024 -> drop/create (ToDo-13/09)."""
    client = FakeClient(existing=True)
    client.vectors = VectorParams(size=768, distance=Distance.COSINE)
    monkeypatch.setattr(indexer, "_get_client", lambda: client)
    ensure_collection()
    assert client.delete_collection_calls == 1
    assert client.create_collection_calls == 1
    assert client.points == {}  # старые точки ушли вместе с коллекцией


def test_ensure_collection_named_vectors_matched_size_noop(monkeypatch):
    """Named Vectors (Dict[str, VectorParams]) с нужной размерностью — no-op."""
    client = FakeClient(existing=True)
    client.vectors = {
        "dense": VectorParams(
            size=indexer._get_settings().qdrant.vector_size,
            distance=Distance.COSINE,
        )
    }
    monkeypatch.setattr(indexer, "_get_client", lambda: client)
    ensure_collection()
    assert client.delete_collection_calls == 0
    assert client.create_collection_calls == 0


def test_ensure_collection_named_vectors_mismatch_drop_create(monkeypatch):
    """Named Vectors без нужной размерности -> drop/create."""
    client = FakeClient(existing=True)
    client.vectors = {"dense": VectorParams(size=768, distance=Distance.COSINE)}
    monkeypatch.setattr(indexer, "_get_client", lambda: client)
    ensure_collection()
    assert client.delete_collection_calls == 1
    assert client.create_collection_calls == 1


# --- 2. embed: батчи по 32, 3 ретрая, исключение после 3 неудач ---------------


def test_embed_batches_of_32(monkeypatch):
    texts = [f"text {i}" for i in range(70)]  # 32 + 32 + 6
    mock = OllamaMock()
    monkeypatch.setattr(indexer.requests, "post", mock)
    result = embed(texts)
    assert len(mock.calls) == 3
    sizes = [len(c["json"]["input"]) for c in mock.calls]
    assert sizes == [32, 32, 6]
    assert all("/api/embed" in c["url"] for c in mock.calls)
    expected_model = indexer._get_settings().ollama.model
    assert all(expected_model == c["json"]["model"] for c in mock.calls)
    assert len(result) == 70
    assert result[0] == VECTOR
    assert result[69] == VECTOR


def test_embed_retries_up_to_3(monkeypatch):
    texts = ["one", "two"]
    mock = OllamaMock(fail_times=2)  # 2 неудачи, 3-я попытка успешна
    monkeypatch.setattr(indexer.requests, "post", mock)
    result = embed(texts)
    assert len(mock.calls) == 3
    assert len(result) == 2


def test_embed_fails_after_three_attempts(monkeypatch):
    texts = ["one"]
    mock = OllamaMock(fail_times=10)
    monkeypatch.setattr(indexer.requests, "post", mock)
    with pytest.raises(EmbeddingError):
        embed(texts)
    assert len(mock.calls) == 3


def test_embed_empty_input(monkeypatch):
    called = []

    def fake_post(*a, **kw):
        called.append(1)
        raise AssertionError("post не должен вызываться на пустом входе")

    monkeypatch.setattr(indexer.requests, "post", fake_post)
    assert embed([]) == []
    assert not called


# --- 3. Point id = uuid5(rel#chunk_idx); payload: metadata.path = rel --------


def test_index_directory_point_ids_and_payload(fake_client, ollama, docs_dir):
    report = index_directory(str(docs_dir))
    assert isinstance(report, IndexReport)
    assert report.indexed_files == 8
    assert report.skipped_files == 0
    assert report.deleted_files == 0
    assert report.chunks == DOCS_DIR_CHUNKS  # 2+1+1+2+1+2+1+1

    points = fake_client.points
    # metadata.path — rel с POSIX-слэшами, не абсолютный
    stored_paths = {
        p.payload["metadata"]["path"] for p in points.values()
    }
    assert stored_paths == DOCS_DIR_FILES
    assert all("\\" not in path for path in stored_paths)
    assert all(not os.path.isabs(path) for path in stored_paths)

    pid0 = _rid("a.md", 0)
    assert pid0 in points
    p = points[pid0]
    assert p.payload["content"].startswith("A\n")  # chunker вырезает "# " из заголовка
    meta = p.payload["metadata"]
    assert meta["path"] == "a.md"
    assert meta["chunk_idx"] == 0
    assert meta["header"] == "A"
    real_hash = hashlib.sha256(
        open(os.path.join(str(docs_dir), "a.md"), "rb").read()
    ).hexdigest()
    assert meta["file_hash"] == real_hash
    assert p.payload["embedding"] == VECTOR
    assert p.vector == VECTOR
    # Содержимое чанка — не хэш, не пусто: это реальный контент файла.
    assert len(p.payload["content"]) > 10
    # id детерминированы от rel (и не зависят от корня обхода)
    assert _rid("b.md", 0) in points
    assert _rid("sub/c.md", 0) in points
    assert _rid("sub/deep.csv", 0) in points
    assert _rid("table.csv", 0) in points
    assert _rid("table.csv", 1) in points
    # неподдерживаемый файл не индексируется
    assert "virus.exe" not in stored_paths


def test_index_directory_skips_unsupported_extensions(fake_client, ollama, docs_dir):
    """Только расширения из SUPPORTED_SUFFIXES: .exe и прочие игнорируются."""
    report = index_directory(str(docs_dir))
    indexed_names = {os.path.basename(p) for p in DOCS_DIR_FILES}
    assert "virus.exe" not in indexed_names
    assert report.indexed_files == len(DOCS_DIR_FILES)
    upserted_paths = {
        pt.payload["metadata"]["path"]
        for batch in fake_client.upsert_calls
        for pt in batch
    }
    assert all(
        os.path.splitext(path)[1].lower() in SUPPORTED_SUFFIXES
        for path in upserted_paths
    )


def test_index_directory_uppercase_suffix_is_indexed(tmp_path, fake_client, ollama):
    """Расширения сравниваются регистронезависимо (README.MD, DATA.CSV)."""
    d = tmp_path / "md"
    d.mkdir()
    (d / "README.MD").write_text("# Readme\n\nТекст.\n", "utf-8")
    (d / "DATA.CSV").write_text("k,v\na,1\n", "utf-8")
    (d / "SKIP.EXE").write_text("binary", "utf-8")
    report = index_directory(str(d))
    assert report.indexed_files == 2
    paths = {p.payload["metadata"]["path"] for p in fake_client.points.values()}
    assert paths == {"README.MD", "DATA.CSV"}


def test_point_id_independent_of_root(tmp_path, fake_client, ollama):
    """Один и тот же rel даёт одинаковые id при смене корня монтирования."""
    (tmp_path / "v1").mkdir()
    (tmp_path / "v2").mkdir()
    (tmp_path / "v1" / "docs").mkdir()
    (tmp_path / "v2" / "docs").mkdir()
    for v in ("v1", "v2"):
        (tmp_path / v / "docs" / "doc.md").write_text("# D\n\nТекст.\n", "utf-8")
    index_directory(str(tmp_path / "v1" / "docs"))
    ids_v1 = set(fake_client.points)
    fake_client.points.clear()
    index_directory(str(tmp_path / "v2" / "docs"))
    ids_v2 = set(fake_client.points)
    assert ids_v1 == ids_v2 == {_rid("doc.md", 0)}


# --- 4. Повторный index_directory: indexed=0, skipped=N, upsert не звался -----


def test_reindex_unchanged_files_skips(fake_client, ollama, docs_dir):
    first = index_directory(str(docs_dir))
    assert first.indexed_files == len(DOCS_DIR_FILES)
    upserts_after_first = len(fake_client.upsert_calls)
    assert upserts_after_first == len(DOCS_DIR_FILES)

    ollama.calls.clear()
    fake_client.upsert_calls.clear()
    second = index_directory(str(docs_dir))
    assert second.indexed_files == 0
    assert second.skipped_files == len(DOCS_DIR_FILES)
    assert second.deleted_files == 0
    assert fake_client.upsert_calls == []
    assert ollama.calls == []  # эмбеддинги не запрашиваются


def test_reindex_partial_skip(fake_client, ollama, docs_dir):
    index_directory(str(docs_dir))
    fake_client.upsert_calls.clear()
    # добавляем новый файл, старые не трогаем
    (docs_dir / "new.md").write_text("# New\n\nНовый файл.\n", "utf-8")
    report = index_directory(str(docs_dir))
    assert report.indexed_files == 1
    assert report.skipped_files == len(DOCS_DIR_FILES)
    assert len(fake_client.upsert_calls) == 1
    # новый файл тоже получил rel-путь
    new_points = [
        p
        for p in fake_client.points.values()
        if p.payload["metadata"]["path"] == "new.md"
    ]
    assert len(new_points) == 1


# --- 5. Изменённый файл: delete старых + новые точки, чужие не тронуты -------


def test_changed_file_replaced_others_untouched(fake_client, ollama, docs_dir):
    index_directory(str(docs_dir))
    total_before = len(fake_client.points)
    b_ids = sorted(
        pid
        for pid, p in fake_client.points.items()
        if p.payload["metadata"]["path"] == "b.md"
    )
    a_ids = sorted(
        pid
        for pid, p in fake_client.points.items()
        if p.payload["metadata"]["path"] == "a.md"
    )
    assert a_ids
    fake_client.delete_ids.clear()
    fake_client.upsert_calls.clear()
    # меняем a.md
    (docs_dir / "a.md").write_text("# A\n\nСовсем другой текст A.\n", "utf-8")
    report = index_directory(str(docs_dir))
    assert report.indexed_files == 1
    assert report.skipped_files == len(DOCS_DIR_FILES) - 1

    # delete вызван ровно один раз, по списку id точек a.md (без фильтра)
    assert fake_client.delete_ids == [a_ids]
    assert fake_client.delete_filters == []
    # точки a.md заменены на новые (1 чанк вместо 2), id — от rel
    a_points = [
        p
        for p in fake_client.points.values()
        if p.payload["metadata"]["path"] == "a.md"
    ]
    assert len(a_points) == 1
    assert a_points[0].id == _rid("a.md", 0)
    assert a_points[0].payload["content"].startswith("A\n")
    assert a_points[0].payload["metadata"]["file_hash"] == hashlib.sha256(
        open(os.path.join(str(docs_dir), "a.md"), "rb").read()
    ).hexdigest()
    # точки b.md не затронуты — их id те же
    assert [
        pid
        for pid, p in fake_client.points.items()
        if p.payload["metadata"]["path"] == "b.md"
    ] == b_ids
    assert len(fake_client.points) == total_before - 1  # 2 старых a.md -> 1 новый


# --- 6. Пропавший файл: точки удалены -----------------------------------------


def test_removed_file_points_deleted(fake_client, ollama, docs_dir):
    index_directory(str(docs_dir))
    c_ids = sorted(
        pid
        for pid, p in fake_client.points.items()
        if p.payload["metadata"]["path"] == "sub/c.md"
    )
    assert c_ids
    os.remove(os.path.join(str(docs_dir), "sub", "c.md"))
    fake_client.delete_ids.clear()
    report = index_directory(str(docs_dir))
    assert report.deleted_files == 1
    assert report.indexed_files == 0
    # пропавший файл удаляется одним delete по списку id точек
    assert fake_client.delete_ids == [c_ids]
    assert all(pid not in fake_client.points for pid in c_ids)
    # остальные файлы на месте (включая rel-путь вложенного deep.csv)
    remaining_paths = {
        p.payload["metadata"]["path"] for p in fake_client.points.values()
    }
    assert "a.md" in remaining_paths
    assert "sub/deep.csv" in remaining_paths
    assert "sub/c.md" not in remaining_paths


# --- 10. Миграция абсолютных путей и стабильность id --------------------------


def test_migration_absolute_paths_to_rel(fake_client, ollama, docs_dir):
    """Старые точки с абсолютным metadata.path удаляются, записываются rel-точки.

    Авто-миграция (ToDo-04): абсолютные пути не совпадают с rel-ключами снапшота
    -> попадают в «пропавшие файлы» и удаляются обычным инкрементальным циклом.
    """
    # имитируем старое состояние коллекции: точки с абсолютными путями
    abs_a = os.path.join(str(docs_dir), "a.md")
    abs_c = os.path.join(str(docs_dir), "sub", "c.md")
    fake_client.add_file_points(abs_a, "stale-hash", 2)
    fake_client.add_file_points(abs_c, "stale-hash", 1)
    assert len(fake_client.points) == 3

    report = index_directory(str(docs_dir))
    # старые (несуществующие в каталоге) пути удалены как «пропавшие»
    assert report.deleted_files == 2
    assert report.indexed_files == len(DOCS_DIR_FILES)

    remaining_paths = {
        p.payload["metadata"]["path"] for p in fake_client.points.values()
    }
    # абсолютные пути больше не в коллекции, только rel с POSIX-слэшами
    assert abs_a not in remaining_paths
    assert abs_c not in remaining_paths
    assert all(not os.path.isabs(p) for p in remaining_paths)
    assert remaining_paths == DOCS_DIR_FILES
    # точки a.md перезаписаны с file_hash реального файла, id — от rel
    for idx in range(2):
        assert _rid("a.md", idx) in fake_client.points
    assert fake_client.points[_rid("a.md", 0)].payload["metadata"]["file_hash"] == (
        hashlib.sha256(open(abs_a, "rb").read()).hexdigest()
    )


def test_migration_partial_abs_paths(fake_client, ollama, docs_dir):
    """Смешанная коллекция: abs-точки удаляются, rel-точки переживают skip."""
    abs_b = os.path.join(str(docs_dir), "b.md")
    fake_client.add_file_points(abs_b, "stale-hash", 1)

    report = index_directory(str(docs_dir))
    assert report.deleted_files == 1
    assert report.indexed_files == len(DOCS_DIR_FILES)
    paths = {p.payload["metadata"]["path"] for p in fake_client.points.values()}
    assert paths == DOCS_DIR_FILES


def test_point_ids_stable_when_file_unchanged(fake_client, ollama, docs_dir):
    """Файл не менялся -> id точек те же при повторном прогоне."""
    index_directory(str(docs_dir))
    ids_before = sorted(fake_client.points)
    paths_before = {
        p.payload["metadata"]["path"]: sorted(
            i for i, pp in fake_client.points.items()
            if pp.payload["metadata"]["path"] == p.payload["metadata"]["path"]
        )
        for p in fake_client.points.values()
    }

    second = index_directory(str(docs_dir))
    assert second.skipped_files == len(DOCS_DIR_FILES)
    assert second.indexed_files == 0
    assert sorted(fake_client.points) == ids_before
    # id точек каждого файла совпадают с расчётом от rel
    for rel, expected_ids in paths_before.items():
        assert [pid for pid in expected_ids if pid in fake_client.points] == expected_ids


def test_point_ids_survive_root_change_with_incremental(tmp_path, fake_client, ollama):
    """Смена корня: rel-точки совпавшего файла пропускаются по file_hash."""
    for v in ("v1", "v2"):
        (tmp_path / v).mkdir()
        (tmp_path / v / "doc.txt").write_text("[S]\n\nТекст.\n", "utf-8")
    index_directory(str(tmp_path / "v1"))
    ids_v1 = set(fake_client.points)

    # v2: тот же rel и то же содержимое — файл пропускается без upsert,
    # старые точки остаются (тот же id от rel)
    fake_client.upsert_calls.clear()
    report = index_directory(str(tmp_path / "v2"))
    assert report.skipped_files == 1
    assert report.indexed_files == 0
    assert set(fake_client.points) == ids_v1 == {_rid("doc.txt", 0)}


# --- 7. Нет записей в /data/md -------------------------------------------------


def test_no_write_operations_in_indexer():
    """В indexer.py нет записи в директорию документов (ADR-006/008)."""
    src_path = os.path.join(BACKEND_DIR, "vector_db", "indexer.py")
    with open(src_path, "r", encoding="utf-8") as f:
        src = f.read()
    forbidden = [
        "'w'",
        '"w"',
        ".write(",
        ".unlink(",
        "os.remove",
        "shutil",
        "open(path, 'w'",
        'open(path, "w"',
    ]
    for token in forbidden:
        assert token not in src, f"запрещённая операция записи: {token}"


def test_index_directory_reads_only(fake_client, ollama, docs_dir, monkeypatch):
    """Индексация не меняет файлы каталога (read-only семантика)."""
    before = {
        os.path.join(dp, f): open(os.path.join(dp, f), "rb").read()
        for dp, _d, fs in os.walk(str(docs_dir))
        for f in fs
    }
    index_directory(str(docs_dir))
    after = {
        os.path.join(dp, f): open(os.path.join(dp, f), "rb").read()
        for dp, _d, fs in os.walk(str(docs_dir))
        for f in fs
    }
    assert before == after


# --- 8. collection_exists / query_points используются --------------------------


def test_search_uses_query_points(fake_client):
    fake_client.add_file_points("/data/md/x.md", "hash", 2)
    result = search(VECTOR, limit=2)
    assert fake_client.query_calls == 1
    assert len(result) == 2
    assert all(p.payload["metadata"]["path"] == "/data/md/x.md" for p in result)


def test_delete_file_removes_points(fake_client):
    fake_client.add_file_points("/data/md/x.md", "hash", 2)
    fake_client.add_file_points("/data/md/y.md", "hash", 1)
    removed = delete_file("/data/md/x.md")
    assert removed == 2
    remaining = {
        p.payload["metadata"]["path"] for p in fake_client.points.values()
    }
    assert remaining == {"/data/md/y.md"}


def test_delete_file_no_points_returns_zero(fake_client):
    assert delete_file("/data/md/missing.md") == 0


def test_models_from_settings_not_hardcoded(monkeypatch):
    """Модель эмбеддингов берётся из настроек, не из хардкода."""
    class S:
        class OllamaStub:
            model = "custom-embed-model"
            base_url = "http://mock-ollama:9999"

        ollama = OllamaStub()
        docs = type("D", (), {"path": "/data/md"})()

    monkeypatch.setattr(indexer, "_get_settings", lambda: S())
    mock = OllamaMock()
    monkeypatch.setattr(indexer.requests, "post", mock)
    embed(["текст"])
    assert mock.calls[0]["json"]["model"] == "custom-embed-model"
    assert mock.calls[0]["url"] == "http://mock-ollama:9999/api/embed"


def test_index_directory_reads_config_once(monkeypatch, docs_dir, fake_client, ollama):
    """Кэш настроек: при индексации каталога config.yaml читается ровно один раз."""
    import settings

    monkeypatch.delenv("OLLAMA_LLM_MODEL", raising=False)
    calls = []
    real_build = settings._build_settings

    def counting_build():
        calls.append(1)
        return real_build()

    monkeypatch.setattr(settings, "_build_settings", counting_build)
    report = index_directory(str(docs_dir))

    assert report.indexed_files == len(DOCS_DIR_FILES)
    assert len(calls) == 1  # кэш: один раз на весь каталог из 8 файлов


def test_uuid5_ids_are_deterministic():
    """uuid5(path#chunk_idx) стабилен — основа инкрементальности."""
    path = "/data/md/doc.md"
    id0 = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{path}#0"))
    id0_again = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{path}#0"))
    id1 = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{path}#1"))
    assert id0 == id0_again
    assert id0 != id1


# --- 9. Однопроходная индексация: снапшот, батчи, локальные сравнения ---------


def test_collection_snapshot_builds_file_state_via_pagination():
    """_collection_snapshot: path -> {file_hash, point_ids} одним scroll-циклом."""
    client = FakeClient(scroll_page_size=2)
    client.add_file_points("/data/md/a.md", "hash_a", 3)  # 3 точки -> 2 страницы
    client.add_file_points("/data/md/b.md", "hash_b", 1)
    snapshot = indexer._collection_snapshot(client, "docs")

    assert set(snapshot) == {"/data/md/a.md", "/data/md/b.md"}
    state_a = snapshot["/data/md/a.md"]
    assert state_a.file_hash == "hash_a"
    assert sorted(state_a.point_ids) == sorted(client.points.keys() - {
        pid
        for pid, p in client.points.items()
        if p.payload["metadata"]["path"] == "/data/md/b.md"
    })
    assert snapshot["/data/md/b.md"].file_hash == "hash_b"

    # один scroll-цикл с пагинацией: страницы по 2, последний offset — None
    assert client.scroll_calls == 2
    assert client.scroll_offsets[-1] is None


def test_index_directory_unchanged_files_snapshot_is_O1(
    fake_client, ollama, docs_dir
):
    """Снапшот собирается O(1) scroll-циклом; skip не ходит в Qdrant пофайлово."""
    index_directory(str(docs_dir))
    # 8 файлов, по 1–2 точки: снапшот укладывается в одну страницу по 256.
    snapshot_calls = fake_client.scroll_calls
    assert snapshot_calls <= 2  # 1 цикл (1 вызов) + запас на границу страницы

    fake_client.scroll_calls = 0
    fake_client.scroll_offsets.clear()
    report = index_directory(str(docs_dir))
    assert report.skipped_files == len(DOCS_DIR_FILES)
    assert report.indexed_files == 0
    # На N=8 неизменённых файлах scroll вызван не O(N) раз: один цикл снапшота.
    assert fake_client.scroll_calls == 1
    assert fake_client.delete_ids == []
    assert fake_client.delete_filters == []


def test_skip_makes_no_qdrant_calls_per_file(fake_client, ollama, docs_dir, monkeypatch):
    """При skip в цикле нет ни scroll, ни delete, ни upsert по файлу."""
    index_directory(str(docs_dir))
    calls_log = []

    def guard(*args, **kwargs):
        calls_log.append(args[0] if args else kwargs)
        raise AssertionError("Qdrant-операция не ожидается на skip-файле")

    # следующий index_directory должен ограничиться единственным scroll-циклом
    fake_client.scroll_calls = 0
    real_scroll = fake_client.scroll

    def counting_scroll(*args, **kwargs):
        calls_log.append("scroll")
        return real_scroll(*args, **kwargs)

    monkeypatch.setattr(fake_client, "scroll", counting_scroll)
    monkeypatch.setattr(fake_client, "upsert", guard)
    monkeypatch.setattr(fake_client, "delete", guard)

    report = index_directory(str(docs_dir))
    assert report.skipped_files == len(DOCS_DIR_FILES)
    # один scroll-цикл снапшота, никаких write-операций
    assert calls_log.count("scroll") == 1
    assert "upsert" not in calls_log
    assert "delete" not in calls_log or all(c == "scroll" for c in calls_log)


def test_changed_file_delete_uses_single_point_ids_call(fake_client, ollama, docs_dir):
    """Изменённый файл: ровно один delete по списку id из снапшота."""
    index_directory(str(docs_dir))
    a_ids = sorted(
        pid
        for pid, p in fake_client.points.items()
        if p.payload["metadata"]["path"] == "a.md"
    )

    fake_client.delete_ids.clear()
    (docs_dir / "a.md").write_text("# A\n\nДругой текст.\n", "utf-8")
    report = index_directory(str(docs_dir))

    assert report.indexed_files == 1
    assert fake_client.delete_ids == [a_ids]  # один вызов, явный список id
    remaining_a = [
        p
        for p in fake_client.points.values()
        if p.payload["metadata"]["path"] == "a.md"
    ]
    # старые точки (2) удалены, записана одна новая
    assert len(remaining_a) == 1


def test_upsert_batching(tmp_path, fake_client, ollama):
    """Файл с >UPSERT_BATCH_SIZE чанков пишется порциями по 128 точек."""
    from vector_db.indexer import UPSERT_BATCH_SIZE

    d = tmp_path / "md"
    d.mkdir()
    # ~24 секции по 200 символов -> >128 чанков не выйдет;
    # проще: 130 секций по 100 символов -> 130 чанков.
    sections = "\n\n".join(
        f"## S{i}\n\n{'x' * 100}\n" for i in range(UPSERT_BATCH_SIZE + 2)
    )
    (d / "huge.md").write_text(f"# Huge\n\n{sections}\n", "utf-8")

    report = index_directory(str(d))
    assert report.indexed_files == 1
    chunks = UPSERT_BATCH_SIZE + 2
    assert report.chunks == chunks
    # 130 чанков -> 2 upsert-батча: 128 + 2
    assert [len(b) for b in fake_client.upsert_calls] == [UPSERT_BATCH_SIZE, 2]
    assert sum(len(b) for b in fake_client.upsert_calls) == chunks
    # все точки одного файла имеют rel metadata.path и id от rel
    for batch in fake_client.upsert_calls:
        for pt in batch:
            assert pt.payload["metadata"]["path"] == "huge.md"
            assert pt.id == _rid("huge.md", pt.payload["metadata"]["chunk_idx"])


def test_snapshot_paths_vs_seen_paths_compute_stale(fake_client, ollama, docs_dir):
    """Пропавшие файлы: разность множеств, один delete по id из снапшота."""
    index_directory(str(docs_dir))
    c_ids = sorted(
        pid
        for pid, p in fake_client.points.items()
        if p.payload["metadata"]["path"] == "sub/c.md"
    )

    fake_client.delete_ids.clear()
    os.remove(os.path.join(str(docs_dir), "sub", "c.md"))
    report = index_directory(str(docs_dir))

    assert report.deleted_files == 1
    assert report.skipped_files == len(DOCS_DIR_FILES) - 1
    assert fake_client.delete_ids == [c_ids]


def test_report_fields_unchanged(fake_client, ollama, docs_dir):
    """IndexReport прежний: indexed/skipped/deleted/chunks, errors списком."""
    report = index_directory(str(docs_dir))
    assert report.indexed_files == len(DOCS_DIR_FILES)
    assert report.skipped_files == 0
    assert report.deleted_files == 0
    assert report.chunks == DOCS_DIR_CHUNKS
    assert report.errors == []
