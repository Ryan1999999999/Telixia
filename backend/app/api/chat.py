"""Chat endpoints: streaming (SSE) and synchronous answers."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from sse_starlette.sse import EventSourceResponse

from ..schemas.chat import DoneEvent, ErrorEvent, ErrorResponse, QueryRequest, QueryResponse
from ..services.chat_service import chat_events

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

ERRORS: dict[int | str, dict[str, Any]] = {
    422: {"model": ErrorResponse, "description": "Invalid request (Pydantic validation)"},
    503: {"model": ErrorResponse, "description": "RAG engine or LLM provider unavailable"},
}


@router.post(
    "/stream",
    response_class=EventSourceResponse,
    summary="Ask Telixia, answer streamed token by token (Server-Sent Events)",
    responses={
        200: {
            "description": "text/event-stream. Each event is `event: <type>` + `data: <JSON>`, "
            "in this order: status, sources, token (many), done. "
            "On failure: error. Schemas: see StreamEvent."
        },
        **ERRORS,
    },
)
async def chat_stream(req: QueryRequest, request: Request) -> EventSourceResponse:
    async def sse():
        async for event in chat_events(req):
            if await request.is_disconnected():  # client gone: stop (the engine stops the LLM too)
                break
            yield {"event": event.type, "data": event.model_dump_json()}

    # ping: a comment line every 15 s keeps proxies from closing the stream during long LLM waits
    return EventSourceResponse(sse(), ping=15)


@router.post(
    "/sync",
    response_model=QueryResponse,
    responses=ERRORS,
    summary="Ask Telixia, full answer in one JSON response (blocking)",
)
async def chat_sync(req: QueryRequest) -> QueryResponse:
    done: DoneEvent | None = None
    async for event in chat_events(req):
        if isinstance(event, ErrorEvent):
            raise HTTPException(status_code=503, detail=event.message)
        if isinstance(event, DoneEvent):
            done = event
    if done is None:
        raise HTTPException(status_code=503, detail="no answer produced")
    return QueryResponse(
        session_id=done.session_id,
        message_id=done.message_id,
        query=req.prompt,
        response=done.answer,
        citations=done.sources,
        check=done.check,
        cached=done.cached,
        latency_ms=done.latency_ms,
        timings=done.timings,
    )
