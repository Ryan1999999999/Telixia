"""API contract tests with a fake RAG engine (fast: no LLM, no models, no database)."""

import json

import pytest

from app.schemas.chat import (CheckDTO, CitationDTO, DoneEvent, ErrorEvent, SourcesEvent, StatusEvent,
                              TimingsDTO, TokenEvent)

SOURCE = CitationDTO(n=1, cited=True, title="(RC) Forfait 500 Go 5G+", section="Duree", page=2,
                     rerank_score=10.5, chunk_ids=["u1"])
QUESTION = {"prompt": "Le forfait 500 Go 5G+ est-il sans engagement ?", "session_id": "test-1"}


def fake_events(fail: bool = False):
    async def chat_events(req):
        yield StatusEvent(message="Recherche...")
        if fail:
            yield ErrorEvent(message="RuntimeError: 429 quota")
            return
        yield SourcesEvent(citations=[SOURCE])
        for piece in ("Non, ", "24 mois [1]."):
            yield TokenEvent(content=piece)
        yield DoneEvent(session_id=req.session_id, message_id="m-1", answer="Non, 24 mois [1].",
                        sources=[SOURCE], check=CheckDTO(status="ok", cited=[1]), cached=False,
                        latency_ms=12.0, total_latency_ms=12.0, ttft_ms=5.0, timings=TimingsDTO(encode=1.0))
    return chat_events


@pytest.fixture
def fake_rag(monkeypatch):
    import app.api.chat as chat_api
    monkeypatch.setattr(chat_api, "chat_events", fake_events())


def test_health_reports_each_dependency(client, monkeypatch):
    import app.api.health as health

    async def up():
        return True

    async def down():
        return False

    monkeypatch.setattr(health, "db_is_up", up)
    monkeypatch.setattr(health, "qdrant_is_up", down)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "degraded"
    assert body["services"]["postgres"] is True and body["services"]["qdrant"] is False


@pytest.mark.parametrize("payload, field", [
    ({"prompt": "   "}, "prompt"),
    ({"prompt": "Bonjour ?", "top_k": 50}, "top_k"),
    ({"prompt": "Bonjour ?", "foo": 1}, "foo"),
    ({"prompt": "Prix ?", "filters": {"doc_type": "PDF"}}, "filters.doc_type"),
    ({"prompt": "Bonjour", "session_id": "a b"}, "session_id"),
])
def test_invalid_requests_get_a_clean_422(client, payload, field):
    r = client.post("/api/v1/chat/sync", json=payload)
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_error"
    assert any(d["field"] == field for d in body["details"])
    assert "Traceback" not in r.text
    assert r.headers["x-request-id"] == body["request_id"]


def test_stream_sends_sse_events_in_order(client, fake_rag):
    with client.stream("POST", "/api/v1/chat/stream", json=QUESTION) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        body = "".join(r.iter_text())
    lines = body.splitlines()
    assert [ln.split(": ", 1)[1] for ln in lines if ln.startswith("event: ")] == \
        ["status", "sources", "token", "token", "done"]
    data = [json.loads(ln[len("data: "):]) for ln in lines if ln.startswith("data: ")]
    assert "".join(d["content"] for d in data if d["type"] == "token") == "Non, 24 mois [1]."
    assert data[-1]["check"]["status"] == "ok" and data[-1]["session_id"] == "test-1"


def test_sync_returns_the_full_answer(client, fake_rag):
    r = client.post("/api/v1/chat/sync", json=QUESTION)
    assert r.status_code == 200
    body = r.json()
    assert body["response"] == "Non, 24 mois [1]."
    assert body["citations"][0]["cited"] is True and body["check"]["status"] == "ok"


def test_llm_failure_becomes_a_503(client, monkeypatch):
    import app.api.chat as chat_api
    monkeypatch.setattr(chat_api, "chat_events", fake_events(fail=True))
    r = client.post("/api/v1/chat/sync", json=QUESTION)
    assert r.status_code == 503
    assert r.json()["error"] == "http_503"


def test_openapi_documents_dtos_and_stream_events(client):
    spec = client.get("/openapi.json").json()
    schemas = spec["components"]["schemas"]
    for name in ("QueryRequest", "QueryResponse", "HealthCheckResponse", "StreamEvent", "TokenEvent", "DoneEvent"):
        assert name in schemas, name
    assert "text/event-stream" in spec["paths"]["/api/v1/chat/stream"]["post"]["responses"]["200"]["content"]
