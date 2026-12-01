"""Bridge between the RAG engine and the API: typed events, server-side latency, persistence.

chat_events(request) turns the engine's events into Pydantic DTOs (StatusEvent, SourcesEvent,
TokenEvent, DoneEvent, ErrorEvent). When the answer is complete, the exchange (question, answer,
cited chunks, LLM usage) is saved to PostgreSQL in a background task: the client receives the
"done" event immediately, the database write never delays the HTTP response.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import AsyncGenerator

from pydantic import BaseModel

from telixia.services.rag_engine import query_rag

from ..core.database import AsyncSessionLocal
from ..models.chat import ChatMessage, ChatSession, CitedChunk, LlmCall
from ..schemas.chat import (CheckDTO, CitationDTO, DoneEvent, ErrorEvent, QueryRequest, SourcesEvent,
                            StatusEvent, TimingsDTO, TokenEvent)

logger = logging.getLogger("telixia.api")
_background: set[asyncio.Task] = set()        # keeps a reference so tasks are not garbage-collected


def _where(req: QueryRequest) -> dict | None:
    if not req.filters:
        return None
    where = {k: v for k, v in req.filters.model_dump().items() if v is not None}
    return where or None


async def chat_events(req: QueryRequest) -> AsyncGenerator[BaseModel, None]:
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    first_token_ms: float | None = None
    message_id = str(uuid.uuid4())

    async for ev in query_rag(req.prompt, top_k=req.top_k, where=_where(req)):
        kind = ev["type"]
        if kind == "status":
            yield StatusEvent(message=ev["message"])
        elif kind == "sources":
            yield SourcesEvent(chunks=[CitationDTO(**c) for c in ev["chunks"]])
        elif kind == "token":
            if first_token_ms is None:
                first_token_ms = (time.perf_counter() - t0) * 1000
            yield TokenEvent(content=ev["content"])
        elif kind == "error":
            logger.warning("RAG error for session %s: %s", req.session_id, ev["message"])
            yield ErrorEvent(message=ev["message"])
            return
        elif kind == "done":
            timings = {k: v for k, v in (ev.get("timings") or {}).items() if k in TimingsDTO.model_fields}
            done = DoneEvent(
                session_id=req.session_id, message_id=message_id, answer=ev["answer"],
                sources=[CitationDTO(**c) for c in ev["sources"]], check=CheckDTO(**ev["check"]),
                cached=ev["cached"], latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                ttft_ms=round(first_token_ms, 1) if first_token_ms is not None else None,
                timings=TimingsDTO(**timings))
            task = asyncio.create_task(save_exchange(req, done, ev, started))
            _background.add(task)
            task.add_done_callback(_background.discard)
            yield done


async def save_exchange(req: QueryRequest, done: DoneEvent, ev: dict, started: datetime) -> None:
    """Writes session + question + answer + cited chunks + LLM audit in one transaction."""
    try:
        async with AsyncSessionLocal() as db:
            async with db.begin():
                if await db.get(ChatSession, req.session_id) is None:
                    db.add(ChatSession(id=req.session_id, title=req.prompt[:120]))
                    await db.flush()
                db.add(ChatMessage(session_id=req.session_id, role="user", content=req.prompt,
                                   language=ev.get("language"), created_at=started))
                answer = ChatMessage(
                    id=done.message_id, session_id=req.session_id, role="assistant", content=done.answer,
                    language=ev.get("language"), check_status=done.check.status, cached=done.cached,
                    latency_ms=done.latency_ms, ttft_ms=done.ttft_ms, timings=ev.get("timings"))
                for s in done.sources:
                    answer.cited_chunks.append(CitedChunk(
                        rank=s.n, cited=s.cited, chunk_ids=s.chunk_ids, doc_id=s.doc_id, title=s.title,
                        section=s.section, page=s.page, source_url=s.source_url,
                        rerank_score=s.rerank_score, snippet=s.snippet))
                db.add(answer)
                await db.flush()                          # the message must exist before its audit row
                if not done.cached:
                    usage, llm = ev.get("usage") or {}, ev.get("llm") or {}
                    db.add(LlmCall(message_id=done.message_id, provider=llm.get("provider"),
                                   model=llm.get("model"), prompt_tokens=usage.get("prompt_tokens"),
                                   completion_tokens=usage.get("completion_tokens"), estimated_cost_usd=0.0))
        logger.info("saved exchange %s (session %s)", done.message_id, req.session_id)
    except Exception:
        logger.exception("could not save exchange of session %s", req.session_id)


async def wait_for_pending_saves() -> None:
    """Called at shutdown: lets the last database writes finish."""
    if _background:
        await asyncio.gather(*list(_background), return_exceptions=True)