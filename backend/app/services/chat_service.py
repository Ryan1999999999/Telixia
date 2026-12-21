"""Bridge between the RAG engine and the API: typed events, server-side latency, persistence.

chat_events(request) turns the engine's events into Pydantic DTOs (StatusEvent, SourcesEvent,
TokenEvent, DoneEvent, ErrorEvent). When the answer is complete, the exchange (question, answer,
cited chunks, LLM usage) is saved to PostgreSQL in a background task: the client receives the
"done" event immediately, the database write never delays the HTTP response.

S5: each source gets a 0..1 `confidence`, status events carry a `step`, the "done" event carries
`total_latency_ms` and the LLM token `usage` (used by the frontend for tokens/s). For a cached
answer, `usage` and `timings` are those of the original run, so the frontend can still show them.
`reasoning` tells which hidden-reasoning level the engine chose (adaptive routing) and why.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from collections.abc import AsyncGenerator
from datetime import datetime, timezone

from telixia.services.rag_engine import query_rag

from ..core.database import AsyncSessionLocal
from ..models.chat import ChatMessage, ChatSession, CitedChunk, LlmCall
from ..schemas.chat import (
    CheckDTO,
    CitationDTO,
    DoneEvent,
    ErrorEvent,
    QueryRequest,
    ReasoningDTO,
    SourcesEvent,
    StatusEvent,
    TimingsDTO,
    TokenEvent,
    UsageDTO,
)

logger = logging.getLogger("telixia.api")
_background: set[asyncio.Task] = set()  # keeps a reference so tasks are not garbage-collected

# Confidence = sigmoid((score - CENTER) / SCALE). The mmarco reranker returns raw logits (~0..11):
# a plain sigmoid would give ~1.0 for almost everything. Starting values, to check on the golden set.
CONF_CENTER = 6.0
CONF_SCALE = 1.5


def _confidence(score: float | None) -> float | None:
    if score is None:
        return None
    return round(1 / (1 + math.exp(-(score - CONF_CENTER) / CONF_SCALE)), 3)


def _citation(c: dict) -> CitationDTO:
    return CitationDTO(**{**c, "confidence": _confidence(c.get("rerank_score"))})


def _where(req: QueryRequest) -> dict | None:
    if not req.filters:
        return None
    where = {k: v for k, v in req.filters.model_dump().items() if v is not None}
    return where or None


ChatEvent = StatusEvent | SourcesEvent | TokenEvent | DoneEvent | ErrorEvent


async def chat_events(req: QueryRequest) -> AsyncGenerator[ChatEvent, None]:
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    first_token_ms: float | None = None
    message_id = str(uuid.uuid4())
    sources_sent = False

    async for ev in query_rag(req.prompt, top_k=req.top_k, where=_where(req)):
        kind = ev["type"]
        if kind == "status":
            # before the sources: search; after them: generation (e.g. "Analyse approfondie...")
            yield StatusEvent(step="generation" if sources_sent else "retrieval", message=ev["message"])
        elif kind == "sources":
            sources_sent = True
            yield SourcesEvent(citations=[_citation(c) for c in ev["chunks"]])
            yield StatusEvent(step="generation", message="Rédaction de la réponse...")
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
            latency = round((time.perf_counter() - t0) * 1000, 1)
            # For a cached answer, usage and timings describe the ORIGINAL run (flag `cached`).
            raw_usage = ev.get("usage") or {}
            usage = (
                UsageDTO(
                    prompt_tokens=raw_usage.get("prompt_tokens"), completion_tokens=raw_usage.get("completion_tokens")
                )
                if raw_usage
                else None
            )
            done = DoneEvent(
                session_id=req.session_id,
                message_id=message_id,
                answer=ev["answer"],
                sources=[_citation(c) for c in ev["sources"]],
                check=CheckDTO(**ev["check"]),
                cached=ev["cached"],
                latency_ms=latency,
                total_latency_ms=latency,
                usage=usage,
                reasoning=ReasoningDTO(**ev["reasoning"]) if ev.get("reasoning") else None,
                ttft_ms=round(first_token_ms, 1) if first_token_ms is not None else None,
                timings=TimingsDTO(**timings),
            )
            task = asyncio.create_task(save_exchange(req, done, ev, started))
            _background.add(task)
            task.add_done_callback(_background.discard)
            yield done


async def save_exchange(req: QueryRequest, done: DoneEvent, ev: dict, started: datetime) -> None:
    """Writes session + question + answer + cited chunks + LLM audit in one transaction."""
    try:
        async with AsyncSessionLocal() as db, db.begin():
            if await db.get(ChatSession, req.session_id) is None:
                db.add(ChatSession(id=req.session_id, title=req.prompt[:120]))
                await db.flush()
            db.add(
                ChatMessage(
                    session_id=req.session_id,
                    role="user",
                    content=req.prompt,
                    language=ev.get("language"),
                    created_at=started,
                )
            )
            answer = ChatMessage(
                id=done.message_id,
                session_id=req.session_id,
                role="assistant",
                content=done.answer,
                language=ev.get("language"),
                check_status=done.check.status,
                cached=done.cached,
                latency_ms=done.latency_ms,
                ttft_ms=done.ttft_ms,
                timings=ev.get("timings"),
            )
            for s in done.sources:
                answer.cited_chunks.append(
                    CitedChunk(
                        rank=s.n,
                        cited=s.cited,
                        chunk_ids=s.chunk_ids,
                        doc_id=s.doc_id,
                        title=s.title,
                        section=s.section,
                        page=s.page,
                        source_url=s.source_url,
                        rerank_score=s.rerank_score,
                        snippet=s.snippet,
                    )
                )
            db.add(answer)
            await db.flush()  # the message must exist before its audit row
            if not done.cached:
                usage, llm = ev.get("usage") or {}, ev.get("llm") or {}
                db.add(
                    LlmCall(
                        message_id=done.message_id,
                        provider=llm.get("provider"),
                        model=llm.get("model"),
                        prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"),
                        estimated_cost_usd=0.0,
                    )
                )
        logger.info("saved exchange %s (session %s)", done.message_id, req.session_id)
    except Exception:
        logger.exception("could not save exchange of session %s", req.session_id)


async def wait_for_pending_saves() -> None:
    """Called at shutdown: lets the last database writes finish."""
    if _background:
        await asyncio.gather(*list(_background), return_exceptions=True)
