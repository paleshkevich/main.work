"""Тесты API backend/main.py + backend/routes.py (Шаг 6: API).

Запуск из корня репозитория: python -m pytest backend/tests/test_api.py -v

Сервисы мокаются: реальных Qdrant/Ollama/LLM и сети нет.
Слой retrieval (ToDo-09) мокается целиком: маршруты получают готовый
SearchResult из search_mock.found — indexer.embed/indexer.search маршруты
больше не вызывают (единая точка retrieval.search). Генерация мокается на
OpenAI-совместимом POST {base}/chat/completions (ToDo-05).
Покрываются коды: 200 (контракты, в т.ч. пустой поиск в /api/ask -> 200 без
вызова LLM), 422 (валидация), 502 (сервисы недоступны / LLM вернула
некорректный ответ), 503 (параллельная индексация), 501 (llm.model не задан),
500 без трейсбека.
"""
import json
import os
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
import requests as requests_lib
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import main as main_module  # noqa: E402
import query_log as query_log_module  # noqa: E402
import retrieval as retrieval_module  # noqa: E402
import routes as routes_module  # noqa: E402
import vector_db.indexer as indexer  # noqa: E402
from main import app  # noqa: E402
from retrieval import Found, RetrievalError, SearchResult  # noqa: E402
from settings import LlmSettings  # noqa: E402

VECTOR = [0.1] * 768


# --- Фикстуры: конфиг и моки сервисов ----------------------------------------


class StubSettings:
    """Минимальная замена Settings: без чтения config.yaml и без сети."""

    class Ollama:
        host = "mock-ollama:11434"
        model = "mock-embed-model"
        base_url = "http://mock-ollama:11434"

    ollama = Ollama()

    # реальный dataclass: chat_url считается так же, как в проде
    llm = LlmSettings(
        base_url="http://mock-llm:11434/v1",
        model="mock-llm-model",
        max_tokens=2048,
    )

    class Qdrant:
        host = "mock-qdrant"
        port = 6333
        collection = "docs"

    qdrant = Qdrant()

    class Docs:
        path = "/data/md"

    docs = Docs()

    class Search:
        mode = "crag"  # ADR-015: health отдаёт search_mode из Settings.search

    search = Search()


@pytest.fixture
def log_file(tmp_path):
    """Путь журнала queries.jsonl в tmp_path (каталог logs/ не существует)."""
    return tmp_path / "logs" / "queries.jsonl"


@pytest.fixture(autouse=True)
def stub_settings(monkeypatch, log_file):
    """load_settings и indexer._get_settings -> StubSettings (без сети/файлов).

    query_log.load_settings подменяется отдельно: журнал пишется в tmp_path,
    тесты не трогают реальный logs/.
    """
    monkeypatch.setattr(routes_module, "load_settings", lambda: StubSettings())
    monkeypatch.setattr(indexer, "_get_settings", lambda: StubSettings())
    monkeypatch.setattr(
        query_log_module,
        "load_settings",
        lambda: SimpleNamespace(logs=SimpleNamespace(path=str(log_file))),
    )


@pytest.fixture(autouse=True)
def no_startup_index(monkeypatch):
    """TestClient не запускает startup-индексацию (ADR-013, ToDo-08).

    TestClient при входе в контекст выполняет lifespan startup; реальная
    index_at_startup читает config.yaml и ходит в Qdrant/Ollama — в тестах
    она замокана (индексация проверяется через POST /api/index).
    """
    monkeypatch.setattr(main_module, "index_at_startup", lambda: None)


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


class FakeClient:
    """Мок QdrantClient: get_collections + query_points с заранее заданными точками."""

    def __init__(self, points: Optional[List[Any]] = None, fail: bool = False):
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
    """Мок requests.post: маршрутизация по URL (/api/embed, /chat/completions, /).

    Для маршрутов /ask и /api/ask релевантна только ветка /chat/completions:
    поиск идёт через замоканный retrieval.search, эмбеддинги маршруты не
    вызывают (ToDo-09).
    """

    def __init__(
        self,
        embed_ok: bool = True,
        chat_ok: bool = True,
        root_ok: bool = True,
        answer: str = "Мок-ответ модели",
    ):
        self.calls: List[Dict[str, Any]] = []
        self.embed_ok = embed_ok
        self.chat_ok = chat_ok
        self.root_ok = root_ok
        self.answer = answer

    def __call__(self, url, json=None, timeout=None, **kwargs):
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        if url.endswith("/api/embed"):
            if not self.embed_ok:
                raise requests_lib.exceptions.ConnectionError("mock ollama down")
            batch = json["input"]
            return FakeResponse({"embeddings": [VECTOR[:] for _ in batch]})
        if url.endswith("/chat/completions"):
            if not self.chat_ok:
                raise requests_lib.exceptions.ConnectionError("mock llm down")
            return FakeResponse({"choices": [{"message": {"content": self.answer}}]})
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


class FakeSearch:
    """Мок retrieval.search (ToDo-09): маршруты получают готовый SearchResult.

    found — список Found, которые вернёт поиск (срезается до limit, как
    top-k); error — исключение для эмуляции недоступности (EmbeddingError /
    RequestException -> 502 Ollama, RetrievalError -> 502 Qdrant);
    queries — запросы для журнала (None -> [query], как в dense).
    """

    def __init__(self):
        self.found: List[Found] = []
        self.error: Optional[Exception] = None
        self.queries: Optional[List[str]] = None
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, query: str, limit: int = 5) -> SearchResult:
        self.calls.append({"query": query, "limit": limit})
        if self.error is not None:
            raise self.error
        queries = [query] if self.queries is None else list(self.queries)
        return SearchResult(found=list(self.found[:limit]), queries=queries)


@pytest.fixture
def search_mock(monkeypatch):
    """Мок единой точки поиска: routes_module зовёт retrieval.search (ToDo-09)."""
    mock = FakeSearch()
    monkeypatch.setattr(retrieval_module, "search", mock)
    return mock


def make_found(n: int = 3) -> List[Found]:
    """Найденные чанки (Found) с убывающими скорами — как выдача dense top-k.

    Пути — те же строки metadata.path, что использовались в прежних тестах
    (сами значения трактуются как rel-пути от docs/).
    """
    return [
        Found(
            file=f"/data/md/doc{i}.md",
            text=f"Содержимое чанка {i}",
            score=0.9 - 0.1 * i,
            header=f"Заголовок {i}",
            metadata={
                "path": f"/data/md/doc{i}.md",
                "header": f"Заголовок {i}",
                "chunk_idx": 0,
                "file_hash": "abc",
            },
        )
        for i in range(n)
    ]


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
    класса), поэтому собирается явный dataclass-подобный объект; llm —
    реальный LlmSettings (chat_url считается как в проде).
    """
    return SimpleNamespace(
        ollama=SimpleNamespace(
            host="mock-ollama:11434",
            model="mock-embed-model",
            base_url="http://mock-ollama:11434",
        ),
        llm=LlmSettings(
            base_url="http://mock-llm:11434/v1",
            model=llm_model,
            max_tokens=2048,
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
    assert data["search_mode"] == "crag"  # из StubSettings.search.mode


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


# --- POST /api/search (единая точка retrieval.search, ToDo-09) --------------------


def test_search_returns_contract(client, search_mock):
    search_mock.found = make_found(3)
    response = client.post("/api/search", json={"query": "как настроить qdrant", "limit": 2})
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list) and len(data) == 2  # top-k по limit
    for item in data:
        assert set(item.keys()) == {"content", "metadata", "score"}
        assert isinstance(item["content"], str)
        assert isinstance(item["metadata"], dict)
        assert isinstance(item["score"], float)
    assert data[0]["metadata"]["path"] == "/data/md/doc0.md"
    assert data[0]["content"] == "Содержимое чанка 0"


def test_search_forwards_query_and_limit_to_retrieval(client, search_mock):
    """Маршруты зовут retrieval.search с (query, limit) из тела запроса."""
    search_mock.found = make_found(3)
    client.post("/api/search", json={"query": "как настроить qdrant", "limit": 2})
    assert search_mock.calls == [{"query": "как настроить qdrant", "limit": 2}]


def test_search_default_limit_is_8(client, search_mock):
    search_mock.found = make_found(3)
    response = client.post("/api/search", json={"query": "вопрос"})
    assert response.status_code == 200
    assert len(response.json()) == 3  # найденных 3, limit=8 по умолчанию (ToDo-21)
    assert search_mock.calls[0]["limit"] == 8


def test_search_ollama_down_502(client, search_mock):
    """Ошибка эмбеддинга (EmbeddingError из retrieval) -> 502 Ollama."""
    search_mock.error = indexer.EmbeddingError("Ollama недоступна после 3 попыток")
    response = client.post("/api/search", json={"query": "вопрос"})
    assert response.status_code == 502
    assert "Ollama" in response.json()["detail"]


def test_search_request_exception_502(client, search_mock):
    """Сетевая ошибка эмбеддинга (RequestException) -> 502 Ollama."""
    search_mock.error = requests_lib.exceptions.ConnectionError("mock ollama down")
    response = client.post("/api/search", json={"query": "вопрос"})
    assert response.status_code == 502
    assert "Ollama" in response.json()["detail"]


def test_search_qdrant_down_502(client, search_mock):
    """Ошибка хранилища (RetrievalError из retrieval) -> 502 Qdrant."""
    search_mock.error = RetrievalError("mock qdrant down")
    response = client.post("/api/search", json={"query": "вопрос"})
    assert response.status_code == 502
    assert "Qdrant" in response.json()["detail"]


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
def test_search_422_invalid_payload(client, search_mock, payload):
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
def test_ask_422_invalid_payload(client, search_mock, payload):
    body = {"query": "вопрос", "limit": 5}
    body.update(payload)
    assert client.post("/api/ask", json=body).status_code == 422


def test_search_422_missing_query(client, search_mock):
    assert client.post("/api/search", json={"limit": 5}).status_code == 422


def test_search_limit_boundary_values_ok(client, search_mock):
    """Границы 1 и 50 валидны."""
    search_mock.found = make_found(1)
    assert client.post("/api/search", json={"query": "q", "limit": 1}).status_code == 200
    assert client.post("/api/search", json={"query": "q", "limit": 50}).status_code == 200


# --- POST /api/ask ----------------------------------------------------------------


def test_ask_returns_contract(client, ollama, search_mock):
    search_mock.found = make_found(3)
    response = client.post("/api/ask", json={"query": "что такое RAG", "limit": 3})
    assert response.status_code == 200
    data = response.json()
    assert set(data.keys()) == {"answer", "sources"}
    assert isinstance(data["answer"], str) and data["answer"]
    assert len(data["sources"]) == 3
    for src in data["sources"]:
        assert set(src.keys()) == {"path", "header", "score"}
    assert data["sources"][0]["path"] == "/data/md/doc0.md"


def test_ask_calls_chat_completions_with_required_fields(client, ollama, search_mock):
    """LLM вызывается ровно с POST {base}/chat/completions и обязательными полями."""
    search_mock.found = make_found(2)
    response = client.post("/api/ask", json={"query": "вопрос", "limit": 2})
    assert response.status_code == 200
    chat_calls = [c for c in ollama.calls if c["url"].endswith("/chat/completions")]
    assert len(chat_calls) == 1
    # URL из настроек: base_url стаба + /chat/completions
    assert chat_calls[0]["url"] == "http://mock-llm:11434/v1/chat/completions"
    body = chat_calls[0]["json"]
    assert body["model"] == "mock-llm-model"  # из StubSettings, не хардкод
    assert body["stream"] is False
    assert body["max_tokens"] == 2048  # из StubSettings.llm.max_tokens
    assert body["temperature"] == 0
    assert body["seed"] == 1
    assert body["think"] is False
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][1]["role"] == "user"
    assert "вопрос" in body["messages"][1]["content"]


def test_ask_prompt_contains_chunks_and_sources_match(client, ollama, search_mock):
    """В контекст попадают тексты чанков; sources — те же чанки, что в контексте."""
    search_mock.found = make_found(3)
    response = client.post("/api/ask", json={"query": "вопрос", "limit": 3})
    assert response.status_code == 200
    chat_calls = [c for c in ollama.calls if c["url"].endswith("/chat/completions")]
    user_content = chat_calls[0]["json"]["messages"][1]["content"]
    sources = response.json()["sources"]
    # каждый чанк из sources реально присутствует в контексте
    assert len(sources) == len(search_mock.found)
    for src, found in zip(sources, search_mock.found):
        assert src["path"] == found.file
        assert src["header"] == found.header
        assert found.text in user_content


def test_ask_empty_search_returns_200_without_llm_call(client, ollama, search_mock):
    """Пустой поиск -> 200 с понятным answer, sources=[]; /chat/completions не вызывается."""
    search_mock.found = []  # retrieval.search вернул пустой found
    response = client.post("/api/ask", json={"query": "абракадабра", "limit": 5})
    assert response.status_code == 200
    data = response.json()
    # контракт AskResponse сохранён; отказ-фраза ТЗ (ToDo-06)
    assert set(data.keys()) == {"answer", "sources"}
    assert data["answer"] == "В документах нет ответа"
    assert data["sources"] == []
    # генерация не выполнялась вовсе
    chat_calls = [c for c in ollama.calls if c["url"].endswith("/chat/completions")]
    assert chat_calls == []
    # при этом поиск реально выполнялся: маршруты вызвали retrieval.search
    assert search_mock.calls == [{"query": "абракадабра", "limit": 5}]


def test_ask_llm_model_empty_501(client, ollama, search_mock, monkeypatch):
    """llm.model пуст -> 501, поиск и генерация не вызываются."""
    ollama.calls.clear()
    monkeypatch.setattr(
        routes_module, "load_settings", lambda: make_settings(llm_model="")
    )
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 501
    assert search_mock.calls == []
    assert not [c for c in ollama.calls if c["url"].endswith("/chat/completions")]


def test_ask_llm_model_blank_spaces_501(client, ollama, search_mock, monkeypatch):
    monkeypatch.setattr(
        routes_module, "load_settings", lambda: make_settings(llm_model="   ")
    )
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 501


def test_ask_llm_down_502(client, ollama, search_mock, monkeypatch):
    """Сетевая ошибка при вызове /chat/completions -> 502, не 500."""
    search_mock.found = make_found(1)
    monkeypatch.setattr(routes_module.requests, "post", OllamaMock(chat_ok=False))
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 502


@pytest.mark.parametrize("status", [404, 500])
def test_ask_llm_http_error_502(client, ollama, search_mock, monkeypatch, status):
    """LLM отвечает ошибкой HTTP (404/500) -> 502, не 500."""
    search_mock.found = make_found(1)

    def failing_post(url, json=None, timeout=None, **kw):
        return FakeResponse({"error": "model not found"}, status=status)

    monkeypatch.setattr(routes_module.requests, "post", failing_post)
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 502


def test_ask_llm_invalid_json_payload_502(client, ollama, search_mock, monkeypatch):
    """LLM вернула 200 без choices -> 502, не 500."""
    search_mock.found = make_found(1)

    def bad_post(url, json=None, timeout=None, **kw):
        return FakeResponse({"unexpected": "payload"})

    monkeypatch.setattr(routes_module.requests, "post", bad_post)
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 502
    assert "некорректный" in response.json()["detail"]


def test_ask_llm_empty_content_502(client, ollama, search_mock, monkeypatch):
    """LLM вернула пустой content -> 502, не 500."""
    search_mock.found = make_found(1)

    def empty_post(url, json=None, timeout=None, **kw):
        return FakeResponse({"choices": [{"message": {"content": "   "}}]})

    monkeypatch.setattr(routes_module.requests, "post", empty_post)
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 502


# Теги reasoning-блока qwen3 собираются конкатенацией: литерал в исходнике
# теста не нужен, а routes._THINK_RE режет именно такие подстроки.
_THINK_OPEN = "<" + "think" + ">"
_THINK_CLOSE = "<" + "/think" + ">"

THINK_VARIANTS = [
    _THINK_OPEN + "размышления модели" + _THINK_CLOSE + "Готовый ответ",
    _THINK_OPEN + _THINK_CLOSE + "Готовый ответ",
]


@pytest.mark.parametrize("raw", THINK_VARIANTS)
def test_ask_llm_think_block_stripped(client, ollama, search_mock, monkeypatch, raw):
    """Reasoning-блок think.../think (как в routes._THINK_RE) вырезается из ответа LLM."""
    search_mock.found = make_found(1)

    def think_post(url, json=None, timeout=None, **kw):
        return FakeResponse({"choices": [{"message": {"content": raw}}]})

    monkeypatch.setattr(routes_module.requests, "post", think_post)
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Готовый ответ"


# --- POST /ask (text/plain, контракт ТЗ/ADR-012) -----------------------------------


def _plain_post(client, question: str):
    """POST /ask с телом text/plain (как в ТЗ и eval/run.py)."""
    return client.post(
        "/ask",
        content=question.encode("utf-8"),
        headers={"Content-Type": "text/plain; charset=utf-8"},
    )


def test_ask_plain_contract_200_plain_text_with_sources(client, ollama, search_mock):
    """POST /ask: 200, text/plain; charset=utf-8, не JSON, блок «Источники»."""
    search_mock.found = make_found(3)
    response = _plain_post(client, "Кто основал институт?")
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    text = response.text
    assert not text.lstrip().startswith("{")  # run.py:137: ответ не похож на JSON
    assert text.startswith("Мок-ответ модели")
    # rel-пути в порядке релевантности
    assert text.endswith(
        "Источники:\n- /data/md/doc0.md\n- /data/md/doc1.md\n- /data/md/doc2.md"
    )


def test_ask_plain_sources_unique_in_relevance_order(client, ollama, search_mock):
    """Пути в «Источниках» уникальны (дубликаты файла схлопываются)."""
    search_mock.found = [
        Found(
            file="/data/md/doc0.md",
            text="чанк 0",
            score=0.9,
            header="H0",
            metadata={"path": "/data/md/doc0.md", "header": "H0", "chunk_idx": 0},
        ),
        Found(
            file="/data/md/doc0.md",
            text="чанк 1 того же файла",
            score=0.8,
            header="H1",
            metadata={"path": "/data/md/doc0.md", "header": "H1", "chunk_idx": 1},
        ),
        Found(
            file="/data/md/doc1.md",
            text="чанк 2",
            score=0.7,
            header="H2",
            metadata={"path": "/data/md/doc1.md", "header": "H2", "chunk_idx": 0},
        ),
    ]
    response = _plain_post(client, "вопрос")
    assert response.status_code == 200
    assert response.text.endswith("Источники:\n- /data/md/doc0.md\n- /data/md/doc1.md")


@pytest.mark.parametrize("body", [b"", b"   ", b"\t\n"])
def test_ask_plain_empty_body_422_plain_text(client, ollama, search_mock, body):
    """Пустое тело (или из одних пробелов) -> 422 text/plain, поиск не идёт."""
    response = client.post("/ask", content=body)
    assert response.status_code == 422
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == "Пустой вопрос"
    assert search_mock.calls == []


def test_ask_plain_empty_search_refusal_without_llm(client, ollama, search_mock):
    """Пустой поиск -> точная отказ-фраза без блока источников, LLM не вызывалась."""
    search_mock.found = []
    response = _plain_post(client, "абракадабра")
    assert response.status_code == 200
    assert response.text == "В документах нет ответа"
    assert [c for c in ollama.calls if c["url"].endswith("/chat/completions")] == []
    # поиск выполнялся: маршруты вызвали retrieval.search
    # (дефолт /ask — 8 чанков, эксперимент ToDo-13/02 topk)
    assert search_mock.calls == [{"query": "абракадабра", "limit": 8}]


@pytest.mark.parametrize(
    "raw",
    [
        "„В документах нет ответа“",
        "«В документах нет ответа»",
        "**В документах нет ответа.**",
        "В документах нет ответа на этот вопрос.",
    ],
)
def test_ask_plain_llm_refusal_normalized(client, ollama, search_mock, monkeypatch, raw):
    """LLM-отказ (REFUSAL-паттерн) нормализуется к точной фразе ТЗ."""
    search_mock.found = make_found(1)

    def refusal_post(url, json=None, timeout=None, **kw):
        return FakeResponse({"choices": [{"message": {"content": raw}}]})

    monkeypatch.setattr(routes_module.requests, "post", refusal_post)
    response = _plain_post(client, "вопрос")
    assert response.status_code == 200
    assert response.text == "В документах нет ответа"
    # JSON-маршрут идёт через то же ядро: тот же normalized answer
    api = client.post("/api/ask", json={"query": "вопрос"})
    assert api.json()["answer"] == "В документах нет ответа"


def test_ask_plain_llm_down_502_plain_text_not_json(client, ollama, search_mock, monkeypatch):
    """Ошибка LLM -> 502 text/plain (не JSON): контракт «оба text/plain»."""
    search_mock.found = make_found(1)
    monkeypatch.setattr(routes_module.requests, "post", OllamaMock(chat_ok=False))
    response = _plain_post(client, "вопрос")
    assert response.status_code == 502
    assert response.headers["content-type"].startswith("text/plain")
    assert not response.text.lstrip().startswith("{")
    assert "LLM" in response.text


def test_ask_plain_qdrant_down_502_plain_text(client, ollama, search_mock):
    """Qdrant недоступен при /ask -> 502 text/plain."""
    search_mock.error = RetrievalError("mock qdrant down")
    response = _plain_post(client, "вопрос")
    assert response.status_code == 502
    assert response.headers["content-type"].startswith("text/plain")


def test_ask_plain_llm_model_empty_501_plain_text(client, ollama, search_mock, monkeypatch):
    """llm.model пуст -> 501, для /ask — тоже text/plain."""
    monkeypatch.setattr(
        routes_module, "load_settings", lambda: make_settings(llm_model="")
    )
    response = _plain_post(client, "вопрос")
    assert response.status_code == 501
    assert response.headers["content-type"].startswith("text/plain")
    assert not response.text.lstrip().startswith("{")


def test_ask_plain_chatml_im_markers_stripped(client, ollama, search_mock, monkeypatch):
    """Служебные ChatML-маркеры <|im_start|>/<|im_end|> в ответе LLM вырезаются."""
    search_mock.found = make_found(1)

    def im_post(url, json=None, timeout=None, **kw):
        return FakeResponse({"choices": [{"message": {"content": "Готовый ответ<|im_end|>"}}]})

    monkeypatch.setattr(routes_module.requests, "post", im_post)
    response = _plain_post(client, "вопрос")
    assert response.status_code == 200
    assert response.text == "Готовый ответ\n\nИсточники:\n- /data/md/doc0.md"
    api = client.post("/api/ask", json={"query": "вопрос"})
    assert api.json()["answer"] == "Готовый ответ"


def test_ask_plain_accepts_long_body(client, ollama, search_mock, log_file):
    """Длинное тело (письмо >16k токенов) принимается целиком, без обрезки
    на входе; в поиск и генерацию уходит сжатая форма (ToDo-23, ADR-017):
    вопрос с CSV/дневниковым хвостом не пробивает контекст LLM."""
    search_mock.found = make_found(1)
    question = "вопрос " + "х" * 100_000
    response = _plain_post(client, question)
    assert response.status_code == 200
    assert response.text.startswith("Мок-ответ модели")
    # поиск получил сжатую форму (<= rewrite.question_max_chars), не 100k
    assert len(search_mock.calls[0]["query"]) <= 1500
    chat_calls = [c for c in ollama.calls if c["url"].endswith("/chat/completions")]
    user_content = chat_calls[0]["json"]["messages"][1]["content"]
    assert question not in user_content  # весь вход в LLM не уходит
    assert len(user_content) <= 16000  # бюджет промпта сохранён
    # в журнал пишется полный исходный вопрос (контракт eval)
    entries = _log_entries(log_file)
    assert entries[0]["question"] == question
    assert len(entries[0]["queries"]) == 1 and len(entries[0]["queries"][0]) <= 1500


def test_ask_plain_and_api_same_answer(client, ollama, search_mock):
    """Один и тот же вопрос через /ask и /api/ask -> одинаковый answer."""
    search_mock.found = make_found(2)
    plain = _plain_post(client, "что такое RAG")
    api = client.post("/api/ask", json={"query": "что такое RAG"})
    assert plain.status_code == 200
    assert api.status_code == 200
    plain_answer = plain.text.split("\n\nИсточники:")[0]
    assert plain_answer == api.json()["answer"] == "Мок-ответ модели"


# --- Журнал logs/queries.jsonl (ToDo-07) --------------------------------------------


def _log_entries(log_file):
    """Прочитать журнал: список распарсенных json.loads записей."""
    assert log_file.exists(), "журнал не создан"
    lines = log_file.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_ask_plain_writes_log_entry(client, ollama, search_mock, log_file):
    """POST /ask -> одна строка в журнале: схема ТЗ, rel-пути, порядок по score."""
    search_mock.found = make_found(3)
    response = _plain_post(client, "Кто основал институт?")
    assert response.status_code == 200

    entries = _log_entries(log_file)
    assert len(entries) == 1
    entry = entries[0]
    assert set(entry.keys()) == {"question", "queries", "found", "answer"}
    assert entry["question"] == "Кто основал институт?"
    assert entry["queries"] == ["Кто основал институт?"]  # без rewriting
    assert entry["answer"] == "Мок-ответ модели"
    found = entry["found"]
    assert len(found) == 3
    for chunk, item in zip(found, search_mock.found):
        assert set(chunk.keys()) == {"file", "text", "score"}
        assert chunk["file"] == item.file  # rel-путь из Found.file
        assert chunk["text"] == item.text
        assert isinstance(chunk["score"], float)
    scores = [c["score"] for c in found]
    assert scores == sorted(scores, reverse=True)  # лучшие первыми


def test_ask_api_writes_same_log_once(client, ollama, search_mock, log_file):
    """/api/ask пишет в тот же журнал ровно один раз."""
    search_mock.found = make_found(2)
    response = client.post("/api/ask", json={"query": "что такое RAG", "limit": 2})
    assert response.status_code == 200

    entries = _log_entries(log_file)
    assert len(entries) == 1
    assert entries[0]["question"] == "что такое RAG"
    assert entries[0]["answer"] == "Мок-ответ модели"
    assert len(entries[0]["found"]) == 2


def test_ask_two_questions_two_entries_in_order(client, ollama, search_mock, log_file):
    """Два вопроса подряд (/ask, затем /api/ask) -> две строки в порядке вопросов."""
    search_mock.found = make_found(1)
    assert _plain_post(client, "первый вопрос").status_code == 200
    assert client.post("/api/ask", json={"query": "второй вопрос"}).status_code == 200

    entries = _log_entries(log_file)
    assert [e["question"] for e in entries] == ["первый вопрос", "второй вопрос"]


def test_ask_refusal_also_logged(client, ollama, search_mock, log_file):
    """Отказ-вопрос (пустой поиск) тоже пишет строку: found=[], answer — фраза ТЗ."""
    search_mock.found = []
    response = _plain_post(client, "абракадабра")
    assert response.status_code == 200
    assert response.text == "В документах нет ответа"

    entries = _log_entries(log_file)
    assert len(entries) == 1
    assert entries[0]["question"] == "абракадабра"
    assert entries[0]["answer"] == "В документах нет ответа"
    assert entries[0]["found"] == []


def test_ask_llm_refusal_normalized_logged(client, ollama, search_mock, monkeypatch, log_file):
    """LLM-отказ (нормализованный к фразе ТЗ) пишется в журнал с found найденных чанков."""
    search_mock.found = make_found(1)

    def refusal_post(url, json=None, timeout=None, **kw):
        return FakeResponse({"choices": [{"message": {"content": "**В документах нет ответа.**"}}]})

    monkeypatch.setattr(routes_module.requests, "post", refusal_post)
    response = _plain_post(client, "вопрос")
    assert response.status_code == 200

    entries = _log_entries(log_file)
    assert len(entries) == 1
    assert entries[0]["answer"] == "В документах нет ответа"
    assert len(entries[0]["found"]) == 1


def test_ask_502_no_log_entry(client, ollama, search_mock, monkeypatch, log_file):
    """LLM недоступна (502) — записи в журнале нет: журнал про отвечённые вопросы."""
    search_mock.found = make_found(1)
    monkeypatch.setattr(routes_module.requests, "post", OllamaMock(chat_ok=False))
    response = _plain_post(client, "вопрос")
    assert response.status_code == 502
    assert not log_file.exists()


def test_ask_log_failure_does_not_break_response(client, ollama, search_mock, log_file, capsys):
    """Сбой записи журнала (ошибка доступа) не влияет на HTTP-ответ (телеметрия).

    Родительский путь журнала — обычный файл: os.makedirs внутри log_query
    падает, ошибка уходит в stderr, ответ пользователю не затронут.
    """
    search_mock.found = make_found(1)
    log_file.parent.write_text("not a directory", encoding="utf-8")
    response = _plain_post(client, "вопрос")
    assert response.status_code == 200
    assert response.text.startswith("Мок-ответ модели")
    captured = capsys.readouterr()
    assert "query_log" in captured.err


# --- Внутренняя ошибка: 500 без трейсбека в теле ---------------------------------


def test_unexpected_error_gives_500_json_without_traceback(
    client, qdrant, ollama, monkeypatch, capsys
):
    """Непредвиденная ошибка -> 500, тело — нейтральный JSON без трейсбека."""

    def boom(query, limit=5):
        raise RuntimeError("непредвиденная ошибка")

    # RuntimeError возникает в retrieval.search — вне перехваченных в routes
    # типов (EmbeddingError/RequestException/RetrievalError), значит уходит в
    # глобальный обработчик main.py и превращается в JSON 500.
    monkeypatch.setattr(retrieval_module, "search", boom)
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


# --- ToDo-23 (ADR-017): длинный вход и 400 exceed_context_size -------------------


def _overflow_post(calls=None):
    """Мок requests.post: LLM отвечает 400 exceed_context_size на первый вызов
    (если calls), затем нормальным ответом."""
    calls = calls if calls is not None else []

    def post(url, json=None, timeout=None, **kw):
        calls.append(json)
        if len(calls) == 1:
            err_resp = SimpleNamespace(
                status_code=400,
                text='{"error":{"message":"request exceeds the available context size"}}',
            )
            raise requests_lib.exceptions.HTTPError("400", response=err_resp)
        return FakeResponse({"choices": [{"message": {"content": "Мок-ответ модели"}}]})

    return post


def test_ask_long_question_condensed_before_llm(client, ollama, search_mock, monkeypatch):
    """Длинный вопрос с хвостом сжимается до бюджета: в промпт LLM идёт
    сжатая форма (не весь вход), 200 (ToDo-23)."""
    search_mock.found = make_found(1)
    question = (
        "Сколько ночей было отработано на Отрезке-3М в 2016 году?\n\n"
        + "строка дневника погоды\n" * 5000
    )
    response = client.post("/api/ask", json={"query": question})
    assert response.status_code == 200
    # поиск получил сжатый запрос (первый абзац-вопрос), не 110k
    sent = search_mock.calls[0]["query"]
    assert sent.startswith("Сколько ночей было отработано")
    assert len(sent) <= 1500
    assert "дневника" not in sent
    chat_calls = [c for c in ollama.calls if c["url"].endswith("/chat/completions")]
    user_content = chat_calls[0]["json"]["messages"][1]["content"]
    assert question not in user_content
    assert len(user_content) <= 16000


def test_ask_plain_long_question_logs_full_question(
    client, ollama, search_mock, monkeypatch, log_file
):
    """Журнал: question — полный исходный текст, queries — сжатый (ToDo-23)."""
    search_mock.found = make_found(1)
    question = "Сколько ночей отработано?\n\n" + "данные " * 5000
    response = _plain_post(client, question)
    assert response.status_code == 200
    entries = _log_entries(log_file)
    assert entries[0]["question"] == question  # полный исходник (контракт eval)
    assert len(entries[0]["queries"][0]) <= 1500  # фактически ушедший запрос


def test_ask_retries_on_context_overflow_retry_succeeds(
    client, ollama, search_mock, monkeypatch
):
    """LLM 400 exceed_context_size -> повтор с более сильным сжатием -> 200."""
    search_mock.found = make_found(1)
    calls = []
    monkeypatch.setattr(routes_module.requests, "post", _overflow_post(calls))
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 200
    assert len(calls) >= 2  # первый 400, второй успех
    assert len(calls[1]["messages"][1]["content"]) <= len(calls[0]["messages"][1]["content"])


def test_ask_context_overflow_all_attempts_413(client, ollama, search_mock, monkeypatch):
    """Если все попытки 400 exceed_context_size -> 413 (не 502)."""
    search_mock.found = make_found(1)

    def always_overflow(url, json=None, timeout=None, **kw):
        err_resp = SimpleNamespace(status_code=400, text="exceed_context_size")
        raise requests_lib.exceptions.HTTPError("400", response=err_resp)

    monkeypatch.setattr(routes_module.requests, "post", always_overflow)
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 413
    assert "длинный" in response.json()["detail"].lower()


def test_ask_plain_context_overflow_all_attempts_413_plain_text(
    client, ollama, search_mock, monkeypatch
):
    """/ask: исчерпание попыток 400 -> 413 text/plain (контракт ADR-012)."""
    search_mock.found = make_found(1)

    def always_overflow(url, json=None, timeout=None, **kw):
        err_resp = SimpleNamespace(status_code=400, text="exceed_context_size")
        raise requests_lib.exceptions.HTTPError("400", response=err_resp)

    monkeypatch.setattr(routes_module.requests, "post", always_overflow)
    response = _plain_post(client, "вопрос")
    assert response.status_code == 413
    assert response.headers["content-type"].startswith("text/plain")


def test_ask_other_400_still_502(client, ollama, search_mock, monkeypatch):
    """400 без признака превышения контекста (например, model not found) -> 502,
    как раньше: фоллбэк только для exceed_context_size."""
    search_mock.found = make_found(1)

    def bad_post(url, json=None, timeout=None, **kw):
        return FakeResponse({"error": "model not found"}, status=400)

    monkeypatch.setattr(routes_module.requests, "post", bad_post)
    response = client.post("/api/ask", json={"query": "вопрос"})
    assert response.status_code == 502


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
    assert props["limit"]["default"] == 8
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
    assert "search_mode" in props  # ADR-015: текущий режим поиска в health
    assert props["qdrant"]["type"] == "boolean"
    assert props["ollama"]["type"] == "boolean"
