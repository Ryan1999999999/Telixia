"""Shared pytest fixtures: hermetic tests, no database, no Qdrant, no model, no LLM call.

Why: a test suite must be fast (< 3 s), free (no API quota) and deterministic (the LLM is not).
Every external I/O is replaced by a test double:

    async_client      httpx.AsyncClient on the ASGI app, in memory (no TCP port, no lifespan:
                      so no database init and no model loading)
    fake_chat_events  replaces the whole chat service at the API boundary (API contract tests)
    mock_rag_engine   replaces the RAG engine below the chat service (service logic + persistence)
    fake_db           an in-memory stand-in for the SQLAlchemy AsyncSession
"""

from __future__ import annotations

import os
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Test settings, set BEFORE the app is imported. Environment variables take precedence over .env,
# so even on a developer machine the tests never reach the real database or services.
os.environ.update(
    {
        "API_LOAD_MODELS": "0",
        "RAG_CACHE": "0",
        "POSTGRES_PASSWORD": "test",
        "TELIXIA_RO_PASSWORD": "test",
        "QDRANT_API_KEY": "test",
        "DATABASE_URL": "postgresql+asyncpg://test:test@127.0.0.1:1/test",  # port 1: never a real server
    }
)

from httpx import ASGITransport, AsyncClient

from app.schemas.chat import (
    CheckDTO,
    CitationDTO,
    DoneEvent,
    ErrorEvent,
    SourcesEvent,
    StatusEvent,
    TimingsDTO,
    TokenEvent,
)

SOURCE = CitationDTO(
    n=1,
    cited=True,
    title="(RC) Forfait 500 Go 5G+",
    section="Durée",
    page=2,
    rerank_score=10.5,
    confidence=0.98,
    chunk_ids=["u1"],
)
QUESTION = {"prompt": "Le forfait 500 Go 5G+ est-il sans engagement ?", "session_id": "test-1"}
ANSWER = "Non, 24 mois [1]."


# ------------------------------------------------------------------ HTTP client
@pytest.fixture
def app():
    from main import app as fastapi_app

    yield fastapi_app
    fastapi_app.dependency_overrides.clear()


@pytest.fixture
async def async_client(app) -> AsyncIterator[AsyncClient]:
    """In-memory client: requests go straight to the ASGI app, no network socket."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client


@pytest.fixture(autouse=True)
def reset_sse_state():
    """sse-starlette keeps a global event bound to the first event loop: reset it per test."""
    try:
        from sse_starlette.sse import AppStatus

        AppStatus.should_exit_event = None
    except (ImportError, AttributeError):
        pass
    yield


# ------------------------------------------------------------------ API-level double
def make_chat_events(fail: bool = False) -> Callable[..., AsyncIterator[Any]]:
    """A deterministic replacement for app.services.chat_service.chat_events."""

    async def chat_events(req):
        yield StatusEvent(step="retrieval", message="Recherche...")
        if fail:
            yield ErrorEvent(message="RuntimeError: 429 quota")
            return
        yield SourcesEvent(citations=[SOURCE])
        for piece in ("Non, ", "24 mois [1]."):
            yield TokenEvent(content=piece)
        yield DoneEvent(
            session_id=req.session_id,
            message_id="m-1",
            answer=ANSWER,
            sources=[SOURCE],
            check=CheckDTO(status="ok", cited=[1]),
            cached=False,
            latency_ms=12.0,
            total_latency_ms=12.0,
            ttft_ms=5.0,
            timings=TimingsDTO(encode=1.0),
        )

    return chat_events


@pytest.fixture
def fake_chat_events(monkeypatch):
    import app.api.chat as chat_api

    monkeypatch.setattr(chat_api, "chat_events", make_chat_events())


# ------------------------------------------------------------------ engine-level double
ENGINE_SOURCE = {
    "n": 1,
    "cited": False,
    "doc_id": "doc-1",
    "parent_id": "doc-1::s1",
    "title": "(RC) Offre",
    "section": "Prix",
    "page": 2,
    "source_url": "https://example.org/doc.pdf",
    "rerank_score": 9.0,
    "chunk_ids": ["c1"],
    "snippet": "Prix : 9,99 €",
    "text": "Prix : 9,99 €",
}


def engine_events(cached: bool = False, fail: bool = False) -> list[dict]:
    """Raw events as the RAG engine (telixia.services.rag_engine.query_rag) produces them."""
    if fail:
        return [{"type": "status", "message": "Recherche..."}, {"type": "error", "message": "TimeoutError: llm"}]
    done = {
        "type": "done",
        "question": "q",
        "answer": "9,99 € [1].",
        "language": "fr",
        "sources": [{**ENGINE_SOURCE, "cited": True}],
        "check": {"status": "ok", "cited": [1], "invalid": []},
        "timings": {"encode": 300.0, "rerank": 700.0, "ttft": 900.0, "generation": 1200.0, "unknown": 1.0},
        "usage": {"prompt_tokens": 2000, "completion_tokens": 30},
        "llm": {"provider": "nvidia", "model": "fake-model"},
        "reasoning": {"level": "none", "reason": "fast"},
        "cached": cached,
    }
    return [
        {"type": "status", "message": "Recherche..."},
        {"type": "sources", "chunks": [ENGINE_SOURCE]},
        {"type": "token", "content": "9,99 € "},
        {"type": "token", "content": "[1]."},
        done,
    ]


@pytest.fixture
def mock_rag_engine(monkeypatch):
    """Replaces query_rag (vector search + rerank + LLM) with a scripted async generator.
    Returns the AsyncMock-like recorder so tests can check how the engine was called."""
    import app.services.chat_service as svc

    calls: list[dict] = []
    script: dict[str, Any] = {"events": engine_events()}

    async def fake_query_rag(query, top_k=5, where=None):
        calls.append({"query": query, "top_k": top_k, "where": where})
        for ev in script["events"]:
            yield ev

    monkeypatch.setattr(svc, "query_rag", fake_query_rag)
    return SimpleNamespace(calls=calls, script=script)


# ------------------------------------------------------------------ database double
class FakeSession:
    """Minimal async stand-in for SQLAlchemy's AsyncSession (records what the code writes)."""

    def __init__(self) -> None:
        self.added: list[Any] = []
        self.get = AsyncMock(return_value=None)
        self.flush = AsyncMock()
        self.rollback = AsyncMock()
        self.scalar = AsyncMock(return_value=0)
        self.execute = AsyncMock()

    async def __aenter__(self) -> FakeSession:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    def begin(self) -> FakeSession:  # "async with db.begin():" reuses the same object
        return self

    def add(self, obj: Any) -> None:
        self.added.append(obj)


@pytest.fixture
def fake_db(monkeypatch) -> FakeSession:
    """Every AsyncSessionLocal() in the chat service returns this in-memory session."""
    import app.services.chat_service as svc

    session = FakeSession()
    monkeypatch.setattr(svc, "AsyncSessionLocal", lambda: session)
    return session


@pytest.fixture
def override_db(app) -> FakeSession:
    """Same fake session injected into the endpoints through FastAPI's dependency_overrides."""
    from app.core.database import get_db_session

    session = FakeSession()

    async def _session():
        yield session

    app.dependency_overrides[get_db_session] = _session
    return session
