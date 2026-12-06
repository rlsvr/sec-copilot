from unittest.mock import Mock

from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.api import (
    app,
    get_index_status_provider,
    get_model_status_provider,
    get_rag_service_provider,
)
from app.errors import ModelInvocationError, ModelRateLimitError, ModelTimeoutError, StorageError

client = TestClient(app)


class FakeRag:
    def __init__(self, *, docs=None, error=None):
        self.docs = docs or []
        self.error = error
        self.last_request = None

    def ask(self, question, ticker=None):
        self.last_request = (question, ticker)
        if self.error:
            raise self.error
        return {"answer": "The filing describes supplier concentration.", "documents": self.docs}


def override_rag(fake):
    app.dependency_overrides[get_rag_service_provider] = lambda: lambda: fake


def test_health_is_liveness_only():
    def unavailable():
        raise StorageError("db down")

    # Even a failing database check must not affect liveness.
    app.dependency_overrides[get_index_status_provider] = lambda: unavailable
    try:
        response = client.get("/health")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_requires_a_reachable_model():
    app.dependency_overrides[get_index_status_provider] = lambda: lambda: False
    app.dependency_overrides[get_model_status_provider] = lambda: lambda: True
    try:
        assert client.get("/ready").json() == {"status": "ok", "index": "ready", "model": "reachable"}
    finally:
        app.dependency_overrides.clear()


def test_ready_reports_an_empty_index_as_degraded():
    app.dependency_overrides[get_index_status_provider] = lambda: lambda: True
    app.dependency_overrides[get_model_status_provider] = lambda: lambda: True
    try:
        response = client.get("/ready")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503
    assert response.json() == {"status": "degraded", "index": "empty", "model": "unknown"}


def test_ready_reports_an_unreachable_model():
    app.dependency_overrides[get_index_status_provider] = lambda: lambda: False
    app.dependency_overrides[get_model_status_provider] = lambda: lambda: False
    try:
        response = client.get("/ready")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503
    assert response.json() == {"status": "degraded", "index": "ready", "model": "unreachable"}


def test_ready_skips_the_model_probe_when_the_index_check_fails():
    def unavailable():
        raise StorageError("db down")

    model_probe = Mock(side_effect=AssertionError("model probe must not run"))
    app.dependency_overrides[get_index_status_provider] = lambda: unavailable
    app.dependency_overrides[get_model_status_provider] = lambda: model_probe
    try:
        response = client.get("/ready")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503
    assert response.json() == {"status": "degraded", "index": "unavailable", "model": "unknown"}
    model_probe.assert_not_called()


def test_success_returns_sources_and_normalizes_ticker():
    doc = Document(
        page_content="A material excerpt.",
        metadata={"document_id": "nvidia-2025-risk", "ticker": "NVDA", "filing_type": "10-K", "period": "FY2025", "section": "Risk Factors"},
    )
    fake = FakeRag(docs=[doc])
    override_rag(fake)
    try:
        response = client.post("/api/v1/ask", json={"question": "What are the supply risks?", "ticker": " nvda "})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json()["sources"][0]["document_id"] == "nvidia-2025-risk"
    assert fake.last_request == ("What are the supply risks?", "NVDA")


def test_invalid_question_returns_422_before_storage_initialization():
    provider = Mock(side_effect=StorageError("db down"))
    app.dependency_overrides[get_rag_service_provider] = lambda: provider
    try:
        response = client.post("/api/v1/ask", json={"question": "   "})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    provider.assert_not_called()


def test_storage_initialization_error_returns_503():
    provider = Mock(side_effect=StorageError("db down"))
    app.dependency_overrides[get_rag_service_provider] = lambda: provider
    try:
        response = client.post("/api/v1/ask", json={"question": "What changed?"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "storage_error"
    provider.assert_called_once_with()


def test_invalid_empty_question():
    override_rag(FakeRag())
    try:
        response = client.post("/api/v1/ask", json={"question": "   "})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 422
    assert response.json()["error"]["details"][0]["field"] == "question"


def test_no_retrieval_results():
    override_rag(FakeRag())
    try:
        response = client.post("/api/v1/ask", json={"question": "Unrelated question"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json()["sources"] == []


def test_model_timeout_returns_504():
    override_rag(FakeRag(error=ModelTimeoutError("late")))
    try:
        response = client.post("/api/v1/ask", json={"question": "Question"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "model_timeout"


def test_model_error_returns_502():
    override_rag(FakeRag(error=ModelInvocationError("offline")))
    try:
        response = client.post("/api/v1/ask", json={"question": "Question"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "model_error"


def test_model_rate_limit_returns_429():
    override_rag(FakeRag(error=ModelRateLimitError("quota")))
    try:
        response = client.post("/api/v1/ask", json={"question": "Question"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "model_rate_limited"
    assert response.headers["Retry-After"] == "60"


def test_storage_error_is_service_unavailable():
    override_rag(FakeRag(error=StorageError("db down")))
    try:
        response = client.post("/api/v1/ask", json={"question": "Question"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "storage_error"


def test_unexpected_error_keeps_the_request_id_and_is_logged(monkeypatch):
    from app import api

    logger = Mock()
    monkeypatch.setattr(api, "logger", logger)

    def fail():
        raise RuntimeError("boom")

    app.dependency_overrides[get_rag_service_provider] = lambda: fail
    try:
        response = client.post(
            "/api/v1/ask",
            json={"question": "Question"},
            headers={"X-Request-ID": "unhandled-500"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 500
    assert response.headers["X-Request-ID"] == "unhandled-500"
    assert response.json()["error"]["code"] == "internal_error"
    assert logger.exception.call_count == 1
    assert any(call.args[0] == "http_request" for call in logger.info.call_args_list)


def test_valid_request_id_is_echoed():
    override_rag(FakeRag())
    try:
        response = client.post(
            "/api/v1/ask",
            json={"question": "Question"},
            headers={"X-Request-ID": "abc-123"},
        )
    finally:
        app.dependency_overrides.clear()
    assert response.headers["X-Request-ID"] == "abc-123"


def test_invalid_request_id_is_replaced():
    override_rag(FakeRag())
    try:
        response = client.post(
            "/api/v1/ask",
            json={"question": "Question"},
            headers={"X-Request-ID": "bad value"},
        )
    finally:
        app.dependency_overrides.clear()
    request_id = response.headers["X-Request-ID"]
    assert request_id != "bad value"
    assert len(request_id) == 36
