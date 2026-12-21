"""Integration tests of the FastAPI endpoints through httpx.AsyncClient + ASGITransport (in memory).

The HTTP layer is real (routing, Pydantic validation, middlewares, error handlers, SSE encoding);
everything behind it is a deterministic double (see conftest.py).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from tests.conftest import ANSWER, QUESTION, make_chat_events

# ====================================================================== health


async def test_health_all_services_up(async_client, monkeypatch):
    import app.api.health as health

    async def up():
        return True

    monkeypatch.setattr(health, "db_is_up", up)
    monkeypatch.setattr(health, "qdrant_is_up", up)
    monkeypatch.setattr(health, "llm_configured", lambda: True)
    monkeypatch.setattr(health.RagEngine, "loaded", classmethod(lambda cls: True))

    r = await async_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "healthy"
    assert set(body["services"]) == {"postgres", "qdrant", "llm_configured", "models_loaded"}


async def test_health_degraded_when_a_dependency_is_down(async_client, monkeypatch):
    import app.api.health as health

    async def up():
        return True

    async def down():
        return False

    monkeypatch.setattr(health, "db_is_up", up)
    monkeypatch.setattr(health, "qdrant_is_up", down)
    r = await async_client.get("/health")
    body = r.json()
    assert body["status"] == "degraded"
    assert body["services"]["postgres"] is True and body["services"]["qdrant"] is False


@pytest.mark.parametrize("status, expected", [(200, True), (401, False)])
async def test_qdrant_probe_uses_the_http_api(monkeypatch, status, expected):
    import app.api.health as health

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"], seen["key"] = str(request.url), request.headers.get("api-key")
        return httpx.Response(status)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        health.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
    )
    assert await health.qdrant_is_up() is expected
    assert seen["url"].endswith("/collections") and seen["key"] == "test"


async def test_qdrant_probe_handles_network_errors(monkeypatch):
    import app.api.health as health

    def handler(request):
        raise httpx.ConnectError("refused")

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        health.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
    )
    assert await health.qdrant_is_up() is False


def test_llm_configured_reads_the_provider_key(monkeypatch):
    import app.api.health as health

    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_API_KEY", "x")
    assert health.llm_configured() is True
    monkeypatch.delenv("NVIDIA_API_KEY")
    assert health.llm_configured() is False


# ====================================================================== validation & errors


@pytest.mark.parametrize(
    "payload, field",
    [
        ({"prompt": ""}, "prompt"),
        ({"prompt": "   "}, "prompt"),
        ({"prompt": "Bonjour ?", "top_k": 0}, "top_k"),
        ({"prompt": "Bonjour ?", "top_k": 50}, "top_k"),
        ({"prompt": "Bonjour ?", "foo": 1}, "foo"),
        ({"prompt": "Prix ?", "filters": {"doc_type": "PDF"}}, "filters.doc_type"),
        ({"prompt": "Bonjour", "session_id": "a b"}, "session_id"),
    ],
)
async def test_invalid_payload_gets_a_clean_422(async_client, payload, field):
    r = await async_client.post("/api/v1/chat/sync", json=payload)
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_error"
    assert any(d["field"] == field for d in body["details"])
    assert "Traceback" not in r.text
    assert r.headers["x-request-id"] == body["request_id"]
    assert float(r.headers["x-process-time-ms"]) >= 0


async def test_unknown_route_is_a_json_404(async_client):
    r = await async_client.get("/does-not-exist")
    assert r.status_code == 404 and r.json()["error"] == "http_404"


async def test_unexpected_exception_is_a_clean_500(app, monkeypatch):
    import app.api.chat as chat_api

    async def boom(req):
        raise RuntimeError("secret internal detail")
        yield  # pragma: no cover  (makes it an async generator)

    monkeypatch.setattr(chat_api, "chat_events", boom)
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r = await client.post("/api/v1/chat/sync", json=QUESTION)
    assert r.status_code == 500
    assert "secret internal detail" not in r.text and "Traceback" not in r.text


# ====================================================================== chat (sync)


async def test_sync_returns_the_full_answer(async_client, fake_chat_events):
    r = await async_client.post("/api/v1/chat/sync", json=QUESTION)
    assert r.status_code == 200
    body = r.json()
    assert body["response"] == ANSWER and body["query"] == QUESTION["prompt"]
    assert body["citations"][0]["cited"] is True and body["check"]["status"] == "ok"
    assert body["latency_ms"] > 0


async def test_llm_failure_becomes_a_503(async_client, monkeypatch):
    import app.api.chat as chat_api

    monkeypatch.setattr(chat_api, "chat_events", make_chat_events(fail=True))
    r = await async_client.post("/api/v1/chat/sync", json=QUESTION)
    assert r.status_code == 503 and r.json()["error"] == "http_503"


async def test_no_done_event_is_a_503(async_client, monkeypatch):
    import app.api.chat as chat_api

    async def silent(req):
        return
        yield  # pragma: no cover

    monkeypatch.setattr(chat_api, "chat_events", silent)
    r = await async_client.post("/api/v1/chat/sync", json=QUESTION)
    assert r.status_code == 503


# ====================================================================== chat (SSE stream)


def parse_sse(raw: str) -> list[tuple[str, dict]]:
    """Splits a text/event-stream body into (event name, JSON data) pairs; ignores ': ping' comments."""
    events = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        name, data = None, None
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data = json.loads(line[len("data:") :].strip())
        if name and data is not None:
            events.append((name, data))
    return events


async def test_stream_protocol(async_client, fake_chat_events):
    async with async_client.stream("POST", "/api/v1/chat/stream", json=QUESTION) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        raw = "".join([chunk async for chunk in r.aiter_text()])

    events = parse_sse(raw)
    assert [name for name, _ in events] == ["status", "sources", "token", "token", "done"]
    assert all(name == data["type"] for name, data in events)  # event name = JSON type
    assert "".join(d["content"] for n, d in events if n == "token") == ANSWER
    done = events[-1][1]
    assert done["answer"] == ANSWER and done["session_id"] == "test-1"
    assert done["sources"][0]["n"] == 1 and done["check"]["status"] == "ok"


async def test_stream_through_the_real_chat_service(async_client, mock_rag_engine, fake_db):
    """End to end inside the backend: HTTP -> SSE -> chat service -> (mocked) engine -> fake DB."""
    async with async_client.stream("POST", "/api/v1/chat/stream", json=QUESTION) as r:
        raw = "".join([chunk async for chunk in r.aiter_text()])
    names = [n for n, _ in parse_sse(raw)]
    assert names == ["status", "sources", "status", "token", "token", "done"]
    done = parse_sse(raw)[-1][1]
    assert done["usage"]["completion_tokens"] == 30 and done["reasoning"]["reason"] == "fast"


async def test_stream_error_event(async_client, monkeypatch):
    import app.api.chat as chat_api

    monkeypatch.setattr(chat_api, "chat_events", make_chat_events(fail=True))
    async with async_client.stream("POST", "/api/v1/chat/stream", json=QUESTION) as r:
        assert r.status_code == 200  # errors travel inside the stream
        raw = "".join([chunk async for chunk in r.aiter_text()])
    events = parse_sse(raw)
    assert [n for n, _ in events] == ["status", "error"]
    assert "429" in events[-1][1]["message"]


async def test_stream_rejects_an_invalid_payload_before_streaming(async_client):
    r = await async_client.post("/api/v1/chat/stream", json={"prompt": ""})
    assert r.status_code == 422 and r.headers["content-type"].startswith("application/json")


# ====================================================================== documents & history


async def test_document_provenance(async_client, override_db):
    row = {
        "doc_id": "mobile_x",
        "title": "(RC) Mobicarte",
        "doc_type": "RC",
        "source_url": None,
        "publication_date": "2026-02-05",
        "n_pages": 2,
        "sha256": "ab" * 32,
        "ingested_at": "2026-11-26T23:21:30Z",
    }
    result = MagicMock()
    result.mappings.return_value.first.return_value = row
    override_db.execute.return_value = result

    r = await async_client.get("/api/v1/documents/mobile_x")
    assert r.status_code == 200 and r.json()["sha256"] == "ab" * 32
    params = override_db.execute.await_args.args[1]
    assert params == {"doc_id": "mobile_x"}  # parameterised query


async def test_unknown_document_is_a_404(async_client, override_db):
    result = MagicMock()
    result.mappings.return_value.first.return_value = None
    override_db.execute.return_value = result
    r = await async_client.get("/api/v1/documents/nope")
    assert r.status_code == 404 and "nope" in r.json()["message"]


async def test_history_is_paginated(async_client, override_db):
    message = SimpleNamespace(
        id="m-1",
        session_id="s-1",
        content="9,99 €",
        check_status="ok",
        cached=False,
        latency_ms=1200.0,
        ttft_ms=900.0,
        created_at=datetime(2026, 12, 21, tzinfo=timezone.utc),
    )
    override_db.scalar.return_value = 1
    result = MagicMock()
    result.all.return_value = [(message, "Prix ?", 3)]
    override_db.execute.return_value = result

    r = await async_client.get("/api/v1/history", params={"limit": 5, "offset": 0, "session_id": "s-1"})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 1 and body["limit"] == 5
    assert body["items"][0] == {**body["items"][0], "question": "Prix ?", "n_sources": 3, "answer": "9,99 €"}


async def test_history_limit_is_validated(async_client):
    r = await async_client.get("/api/v1/history", params={"limit": 1000})
    assert r.status_code == 422


# ====================================================================== OpenAPI contract


async def test_openapi_documents_dtos_and_stream_events(async_client):
    spec = (await async_client.get("/openapi.json")).json()
    schemas = spec["components"]["schemas"]
    for name in (
        "QueryRequest",
        "QueryResponse",
        "HealthCheckResponse",
        "StreamEvent",
        "TokenEvent",
        "DoneEvent",
        "DocumentInfo",
    ):
        assert name in schemas, name
    assert "text/event-stream" in spec["paths"]["/api/v1/chat/stream"]["post"]["responses"]["200"]["content"]
