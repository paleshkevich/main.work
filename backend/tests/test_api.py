"""Тесты API backend/main.py + backend/routes.py (Шаг 6: API).

Запуск из корня репозитория: python -m pytest backend/tests/test_api.py -v

Qdrant, Ollama и конфиг мокаются: реальных сервисов и сети нет.
Покрываются коды: 200 (контракты, в т.ч. пустой поиск в /api/ask -> 200 без
вызова LLM), 422 (валидация), 502 (сервисы недоступны), 503 (параллельная
индексация), 501 (llm_model не задан), 500 без трейсбека.
"""
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import pytest
import requests as requests_lib
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import routes as routes_module  # noqa: E402
import vector_db.indexer as indexer  # noqa: E402
from main import app  # noqa: E402

VECTOR = [0.1] * 768


# --- Фикстуры: конфиг и моки сервисов ----------------------------------------


class StubSettings:
    """Минимальная замена Settings: без чтения config.yaml и без сети."""

    class Ollama:
        host = "mock-ollama:11434"
        model = "mock-embed-model"
        llm_model = "mock-llm-model"
        base_url = "http://mock-ollama:11434"

    ollama = Ollama()

    class Qdrant:
        host = "mock-qdrant"
        port = 6333
        collection = "docs"

    qdrant = Qdrant()

    class Docs:
        path = "/data/md"

    docs = Docs()


@pytest.fixture(autouse=True)
def stub_settings(monkeypatch):
    """load_settings и indexer._get_settings -> StubSettings (без сети/файлов)."""
    monkeypatch.setattr(routes_module, "load_settings", lambda: StubSettings())
    monkeypatch.setattr(indexer, "_get_settings", lambda: StubSettings())


class FakeResponse:
    """Заглушка ответа requests (Ollama)."""

    def __init__(self, payload: Dict[str, Any], status: int = 200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests_lib.exceptions.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class FakePoint:
    """Заглушка точки Qdrant с payload и score."""

    def __init__(self, payload: Dict[str, Any], score: float):
        self.payload = payload
        self.score = score


class FakeClient:
    """Мок QdrantClient: get_collections + query_points с заранее заданными точками."""

    def __init__(self, points: Optional[List[FakePoint]] = None, fail: bool = False):
        self.points = points or []
        self.fail = fail
        self.query_calls = 0
        self.last_query: Optional[Dict[str, Any]] = None

    def get_collections(self):
        if self.fail:
            raise requests_lib.exceptions.ConnectionError("mock qdrant down")
        return {"collections": [{"name": "docs"}]}

    def query_points(self, collection_name, query, limit):
        if self.fail:
            raise requests_lib.exceptions.ConnectionError("mock qdrant down")
        self.query_calls += 1
        self.last_query = {"collection": collection_name, "query": query, "limit": limit}
        return type("R", (), {"points": self.points[:limit]})()


class OllamaMock:
    """Мок requests.post: маршрутизация по URL Ollama (/api/embed, /api/generate, /)."""

    def __init__(
        self,
        embed_ok: bool = True,
        generate_ok: bool = True,
        root_ok: bool = True,
        answer: str = "Мок-ответ модели",
    ):
        self.calls: List[Dict[str, Any]] = []
        self.embed_ok = embed_ok
        self.generate_ok = generate_ok
        self.root_ok = root_ok
        self.answer = answer

    def __call__(self, url, json=None, timeout=None, **kwargs):
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        if url.endswith("/api/embed"):
            if not self.embed_ok:
                raise requests_lib.exceptions.ConnectionError("mock ollama down")
            batch = json["input"]
            return FakeResponse({"embeddings": [VECTOR[:] for _ in batch]})
        if url.endswith("/api/generate"):
            if not self.generate_ok:
                raise requests_lib.exceptions.ConnectionError("mock ollama down")
            return FakeResponse({"response": self.answer})
        # health-check GET /
        if not self.root_ok:
            raise requests_lib.exceptions.ConnectionError("mock ollama down")
        return FakeResponse({"status": "ok"})


class FakeGet:
    """Мок requests.get для health-check GET / Ollama."""

    def __init__(self, ok: bool = True):
        self.ok = ok
        self.calls: List[str] = []

    def __call__(self, url, timeout=None, **kwargs):
        self.calls.append(url)
        if not self.ok:
            raise requests_lib.exceptions.ConnectionError("mock ollama down")
        return FakeResponse({})


@pytest.fixture
def qdrant(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(indexer, "_get_client", lambda: client)
    return client


@pytest.fixture
def ollama(monkeypatch):
    mock = OllamaMock()
    monkeypatch.setattr(routes_module.requests, "post", mock)
    monkeypatch.setattr(routes_module.requests, "get", FakeGet())
    monkeypatch.setattr(indexer.requests, "post", mock)
    return mock


@pytest.fixture
def client():
    return TestClient(app, raise_server_exceptions=False)


def make_settings(llm_model: str = "mock-llm-model"):
    """StubSettings с настраиваемым llm_model.

    Nested-классы не видят параметры функции (замыкание не работает в теле
    класса), поэтому собирается явный dataclass-подобный объект.
    """
    from types import SimpleNamespace

    return SimpleNamespace(
        ollama=SimpleNamespace(
            host="mock-ollama:11434",
            model="mock-embed-model",
            llm_model=llm_model,
            base_url="http://mock-ollama:11434",
        ),
        qdrant=SimpleNamespace(host="mock-qdrant", port=6333, collection="docs"),
        docs=SimpleNamespace(path="/data/md"),
    )


# --- GET /api/health -----------------------------------------------------------


def test_health_ok(client, qdrant, ollama):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["qdrant"] is True
    assert data["ollama"] is True


def test_health_qdrant_down_still_200(client, ollama, monkeypatch):
    monkeypatch.setattr(indexer, "_get_client", lambda: FakeClient(fail=True))
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["qdrant"] is False
    assert data["ollama"] is True


def test_health_ollama_down_still_200(client, qdrant, monkeypatch):
    monkeypatch.setattr(routes_module.requests, "get", FakeGet(ok=False))
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["qdrant"] is True
    assert data["ollama"] is False


def test_health_both_down_still_200(client, monkeypatch):
    monkeypatch.setattr(routes_module.requests, "get", FakeGet(ok=False))
    monkeypatch.setattr(routes_module, "_qdrant_available", lambda: False)
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["qdrant"] is False
    assert data["ollama"] is False


# --- POST /api/index ------------------------------------------------------------


def test_index_returns_report(client, qdrant, ollama, monkeypatch):
    report = indexer.IndexReport(indexed_files=2, skipped_files=1, deleted_files=3, chunks=7)
    monkeypatch.setattr(indexer, "index_directory", lambda root: report)
    response = client.post("/api/index")
    assert response.status_code == 200
    data = response.json()
    assert data == {
        "indexed_files": 2,
        "skipped_files": 1,
        "deleted_files": 3,
        "chunks": 7,
    }


def test_index_uses_docs_path_from_settings(client, qdrant, ollama, monkeypatch):
    seen: Dict[str, str] = {}

    def fake_index(root):
        seen["root"] = root
        return indexer.IndexReport()

    monkeypatch.setattr(indexer, "index_directory", fake_index)
    client.post("/api/index")
    assert seen["root"] == "/data/md"  # путь из StubSettings, не хардкод


def test_index_ollama_down_502(client, qdrant, monkeypatch):
    def fail_index(root):
        raise indexer.EmbeddingError("Ollama недоступна после 3 попыток")

    monkeypatch.setattr(indexer, "index_directory", fail_index)
    response = client.post("/api/index")
    assert response.status_code == 502
    assert "Ollama" in response.json()["detail"]


def test_index_qdrant_down_502(client, qdrant, ollama, monkeypatch):
    def fail_index(root):
        raise requests_lib.exceptions.ConnectionError("mock qdrant down")

    monkeypatch.setattr(indexer, "index_directory", fail_index)
    response = client.post("/api/index")
    assert response.status_code == 502


def test_index_in_progress_503(client, qdrant, ollama, monkeypatch):
    """Параллельный /api/index блокируется: 503, пока первая индексация идёт."""
    release = threading.Event()

    def slow_index(root):
        release.wait(timeout=5)
        return indexer.IndexReport()

    monkeypatch.setattr(indexer, "index_directory", slow_index)

    first_status: List[int] = []

    def first_request():
        first_status.append(client.post("/api/index").status_code)

    thread = threading.Thread(target=first_request)
    thread.start()
    time.sleep(0.2)  # дать первому запросу захватить лок
    second = client.post("/api/index")
    release.set()
    thread.join(timeout=5)

    assert second.status_code == 503
    assert first_status == [200]


def test_index_lock_released_after_error(client, qdrant, monkeypatch):
    """После 502 лок отпущен: следующий запрос не получает ложный 503."""

    def fail(root):
        raise indexer.EmbeddingError("fail")

    monkeypatch.setattr(indexer, "index_directory", fail)
    assert client.post("/api/index").status_code == 502
    monkeypatch.setattr(indexer, "index_directory", lambda root: indexer.IndexReport())
    assert client.post("/api/index").status_code == 200


# --- POST /api/search -----------------------------------------------------------


def _make_points(n: int = 3) -> List[FakePoint]:
    points = []
    for i in range(n):
        points.append(
            FakePoint(
                {
                    "content": f"Содержимое чанка {i}",
                    "metadata": {
                        "path": f"/data/md/doc{i}.md",
                        "header": f"Заголовок {i}",
                        "chunk_idx": 0,
                        "file_hash": "abc",
                    },
                    "embedding": VECTOR,
                },
                score=0.9 - 0.1 * i,
            )
        )
    return points


def test_search_returns_contract(client, qdrant, ollama):
    qdrant.points = _make_points(3)
    response = client.post("/api/search", json={"query": "как настроить qdrant", "limit": 2})
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list) and len(data) == 2
    for item in data:
        assert set(item.keys()) == {"content", "metadata", "score"}
        assert isinstance(item["content"], str)
        assert isinstance(item["metadata"], dict)
        assert isinstance(item["score"], float)
    assert data[0]["metadata"]["path"] == "/data/md/doc0.md"


def test_search_default_limit_is_5(client, qdrant, ollama):
    qdrant.points = _make_points(3)
    response = client.post("/api/search", json={"query": "вопрос"})
    assert response.status_code == 200
    assert len(response.json()) == 3  # точек всего 3, limit=5 по умолчанию
    assert qdrant.last_query["limit"] == 5


def test_search_ollama_down_502(client, qdrant, monkeypatch):
    monkeypatch.setattr(routes_module.requests, "post", OllamaMock(embed_ok=False))
    response = client.post("/api/search", json={"query": "вопрос"})
    assert response.status_code == 502


def test_search_qdrant_down_502(client, ollama, monkeypatch):
    monkeypatch.setattr(indexer, "_get_client", lambda: FakeClient(fail=True))
    response = client.post("/api/search", json={"query": "вопрос"})
    assert response.status_code == 502


# --- Валидация: 422 --------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "   "},
        {"query": "\t\n"},
        {"limit": 0},
        {"limit": 51},
        {"limit": -1},
        {"limit": 999},
    ],
)
def test_search_422_invalid_payload(client, qdrant, ollama, payload):
    body = {"query": "вопрос", "limit": 5}
    body.update(payload)
    assert client.post("/api/search", json=body).status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "  "},
        {"limit": 0},
        {"limit": 51},
    ],
)
def test_ask_422_invalid_payload(client, qdrant, ollama, payload):
    body = {"query": "вопрос", "limit": 5}
    body.update(payload)
    assert client.post("/api/ask", json=body).status_code == 422


def test_search_422_missing_query(client, qdrant, ollama):
    assert client.post("/api/search", json={"limit": 5}).status_code == 422


def test_search_limit_boundary_values_ok(client, qdrant, ollama):
    """Границы 1 и 50 валидны."""
    qdrant.points = _make_points(1)
    assert client.post("/api/search", json={"query": "q", "limit": 1}).status_code == 200
    assert client.post("/api/search", json={"query": "q", "limit": 50}).status_code == 200


# --- POST /api/ask ----------------------------------------------------------------


def test_ask_returns_contract(client, qdrant, ollama):
    qdrant.points = _make_points(3)
    response = client.post("/api/ask", json={"query": "что такое RAG", "limit": 3})
    assert response.status_code == 200
    data = response.json()
    assert set(data.keys()) == {"answer", "sources"}
    assert isinstance(data["answer"], str) and data["answer"]
    assert len(data["sources"]) == 3
    for src in data["sources"]:
        assert set(src.keys()) == {"path", "header", "score"}
    assert data["sources"][0]["path"] == "/data/md/doc0.md"


def test_ask_calls_generate_with_stream_false(client, qdrant, ollama):
    """Ollama вызывается ровно с /api/generate и stream: false; модель из настроек."""
    qdrant.points = _make_points(2)
    response = client.post("/api/ask", json={"query": "вопрос", "limit": 2})
    assert response.status_code == 200
    generate_calls = [c for c in ollama.calls if c["url"].endswith("/api/generate")]
    assert len(generate_calls) == 1
    body = generate_calls[0]["json"]
    assert body["stream"] is False
    assert body["model"] == "mock-llm-model"  # из StubSettings, не хардкод
    assert "вопрос" in body["prompt"]


def test_ask_prompt_contains_chunks_and_sources_match(client, qdrant, ollama):
    """В промпт попадают тексты чанков; sources — те же чанки, что в промпте."""
    qdrant.points = _make_points(3)
    response = client.post("/api/ask", json={"query": "вопрос", "limit": 3})
    assert response.status_code == 200
    generate_calls = [c for c in ollama.calls if c["url"].endswith("/api/generate")]
    prompt = generate_calls[0]["json"]["prompt"]
    sources = response.json()["sources"]
    # каждый чанк из sources реально присутствует в промпте
    points = qdrant.points
    assert len(sources) == len(points)
    for src, point in zip(sources, points):
        assert src["path"] == point.payload["metadata"]["path"]
        assert src["header"] == point.payload["metadata"]["header"]
        assert point.payload["content"] in prompt


def test_ask_empty_search_returns_200_without_llm_call(client, qdrant, ollama):
    """Пустой поиск -> 200 с понятным answer, sources=[]; /api/generate не вызывается."""
    qdrant.points = []  # Qdrant возвращает пустой список точек
    ollama.calls.clear()
    response = client.post("/api/ask", json={"query": "абракадабра", "limit": 5})
    assert response.status_code == 200
    data = response.json()
    # контракт AskResponse сохранён
    assert set(data.keys()) == {"answer", "sources"}
    assert "не найдено" in data["answer"]
    assert data["sources"] == []
    # генерация не выполнялась вовсе
    generate_calls = [c for c in ollama.calls if c["url"].endswith("/api/generate")]
    assert generate_calls == []
    # при этом поиск реально выполнялся: эмбеддинг ушёл в Ollama, запрос
    # к Qdrant был сделан и вернул пустой список
    assert [c for c in ollama.calls if c["url"].endswith("/api/embed")]
    assert qdrant.last_query is not None


def test_ask_llm_model_empty_501(client, qdrant, ollama, monkeypatch):
    """llm_model пуст -> 501, генерация не вызывается."""
    ollama.calls.clear()
    monkeypatch.setattr(
        routes_module, "load_settings", lambda: make_settings(llm_model="")
    )
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 501
    assert not [c for c in ollama.calls if c["url"].endswith("/api/generate")]


def test_ask_llm_model_blank_spaces_501(client, qdrant, ollama, monkeypatch):
    monkeypatch.setattr(
        routes_module, "load_settings", lambda: make_settings(llm_model="   ")
    )
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 501


def test_ask_generate_down_502(client, qdrant, ollama, monkeypatch):
    qdrant.points = _make_points(1)
    monkeypatch.setattr(routes_module.requests, "post", OllamaMock(generate_ok=False))
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 502


def test_ask_generate_http_error_502(client, qdrant, ollama, monkeypatch):
    """Ollama отвечает ошибкой HTTP (например 404 на модель) -> 502, не 500."""
    qdrant.points = _make_points(1)

    def failing_post(url, json=None, timeout=None, **kw):
        if url.endswith("/api/embed"):
            return FakeResponse({"embeddings": [VECTOR[:] for _ in json["input"]]})
        return FakeResponse({"error": "model not found"}, status=404)

    monkeypatch.setattr(routes_module.requests, "post", failing_post)
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 502


def test_ask_generate_invalid_json_payload_502(client, qdrant, ollama, monkeypatch):
    """Ollama вернула 200 без поля response -> 502, не 500."""
    qdrant.points = _make_points(1)

    def bad_post(url, json=None, timeout=None, **kw):
        if url.endswith("/api/embed"):
            return FakeResponse({"embeddings": [VECTOR[:] for _ in json["input"]]})
        return FakeResponse({"unexpected": "payload"})

    monkeypatch.setattr(routes_module.requests, "post", bad_post)
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 502


# --- Внутренняя ошибка: 500 без трейсбека в теле ---------------------------------


def test_unexpected_error_gives_500_json_without_traceback(
    client, qdrant, ollama, monkeypatch, capsys
):
    """Непредвиденная ошибка -> 500, тело — нейтральный JSON без трейсбека."""

    def boom(texts):
        raise RuntimeError("непредвиденная ошибка")

    qdrant.points = _make_points(1)
    # RuntimeError возникает на шаге embed — это вне перехваченных в routes
    # типов (EmbeddingError/RequestException), значит уходит в глобальный
    # обработчик main.py и превращается в JSON 500.
    monkeypatch.setattr(indexer, "embed", boom)
    response = client.post("/api/search", json={"query": "вопрос"})
    assert response.status_code == 500
    text = response.text
    assert "RuntimeError" not in text
    assert "непредвиденная ошибка" not in text
    assert "Traceback" not in text
    assert response.json() == {"detail": "Internal server error"}
    # трейсбек уходит в лог (stdout), а не клиенту
    captured = capsys.readouterr()
    assert "непредвиденная ошибка" in captured.out or "непредвиденная ошибка" in captured.err


# --- Контракты в /openapi.json ----------------------------------------------------


def test_openapi_schema_routes_present(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    spec = response.json()
    for path in ("/api/health", "/api/index", "/api/search", "/api/ask"):
        assert path in spec["paths"], f"нет пути {path} в openapi.json"


def test_openapi_search_request_schema(client):
    spec = client.get("/openapi.json").json()
    schema = spec["components"]["schemas"]["SearchRequest"]
    props = schema["properties"]
    assert props["limit"]["default"] == 5
    assert props["limit"]["minimum"] == 1
    assert props["limit"]["maximum"] == 50
    assert props["query"]["minLength"] == 1


def test_openapi_index_response_fields(client):
    spec = client.get("/openapi.json").json()
    schema = spec["components"]["schemas"]["IndexResponse"]
    for field in ("indexed_files", "skipped_files", "deleted_files", "chunks"):
        assert field in schema["properties"]


def test_openapi_ask_response_sources(client):
    spec = client.get("/openapi.json").json()
    schema = spec["components"]["schemas"]["AskResponse"]
    assert "answer" in schema["properties"]
    assert "sources" in schema["properties"]
    assert set(spec["components"]["schemas"]["AskSource"]["properties"].keys()) >= {
        "path",
        "header",
        "score",
    }


def test_openapi_health_fields(client):
    spec = client.get("/openapi.json").json()
    schema = spec["components"]["schemas"]["HealthResponse"]
    props = schema["properties"]
    assert {"status", "qdrant", "ollama"} <= set(props.keys())
    assert props["qdrant"]["type"] == "boolean"
    assert props["ollama"]["type"] == "boolean"
