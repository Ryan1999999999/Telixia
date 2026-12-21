"""Telixia API (session 4): FastAPI + Pydantic v2 + SSE streaming + async PostgreSQL.

    cd backend
    python -m uvicorn main:app --port 8000
    -> Swagger: http://127.0.0.1:8000/docs

Lifespan: at startup the tables are created if needed and the RAG models are loaded once (~20 s,
in a worker thread). At shutdown pending database writes finish and the connection pool closes.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from pydantic import TypeAdapter
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api import chat, documents, health, history
from app.core.config import API_VERSION, get_api_settings  # first: puts src/ on the path, loads .env
from app.core.database import engine, init_db
from app.schemas.chat import ErrorResponse, StreamEvent
from app.services.chat_service import wait_for_pending_saves
from telixia.services.rag_engine import RagEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
for noisy in ("httpx", "httpcore", "sentence_transformers", "FlagEmbedding"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
logger = logging.getLogger("telixia.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_api_settings()
    try:
        await init_db()
        logger.info("Database ready (schemas chat + audit)")
    except Exception as e:  # the API still starts; /health will say 'degraded'
        logger.error("Database unavailable at startup: %s", e)
    if settings.load_models_at_startup:
        t0 = time.perf_counter()
        try:
            await asyncio.to_thread(RagEngine.get)  # heavy loading, off the event loop
            logger.info("RAG models loaded in %.1f s", time.perf_counter() - t0)
        except Exception as e:
            logger.error("RAG engine could not be loaded: %s", e)
    yield
    await wait_for_pending_saves()
    await engine.dispose()
    logger.info("Shutdown complete")


app = FastAPI(
    title="Telixia API",
    version=API_VERSION,
    description="Governed RAG copilot for Orange marketing / CRM analysts: grounded answers with "
    "citations from Orange contract documents, streamed over Server-Sent Events.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_api_settings().cors_origins,  # never "*": only the frontend origins
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
    expose_headers=["X-Request-ID", "X-Process-Time-ms"],
)


class RequestContextMiddleware:
    """Pure ASGI middleware (safe with streaming responses): request id + time to response headers."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        incoming = dict(scope.get("headers") or [])
        request_id = incoming.get(b"x-request-id", b"").decode("latin-1")[:64] or uuid.uuid4().hex[:12]
        scope.setdefault("state", {})["request_id"] = request_id
        t0 = time.perf_counter()

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers += [
                    (b"x-request-id", request_id.encode("latin-1")),
                    (b"x-process-time-ms", f"{(time.perf_counter() - t0) * 1000:.1f}".encode()),
                ]
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


app.add_middleware(RequestContextMiddleware)


# ------------------------------------------------------------------ error handlers (never a traceback)
def _error(status: int, error: str, message: str, request: Request, details=None) -> JSONResponse:
    body = ErrorResponse(
        error=error, message=message, details=details, request_id=getattr(request.state, "request_id", None)
    )
    return JSONResponse(status_code=status, content=body.model_dump())


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    details = [
        {
            "field": ".".join(str(p) for p in e.get("loc", [])[1:]) or "body",
            "message": e.get("msg"),
            "type": e.get("type"),
        }
        for e in exc.errors()
    ]
    return _error(422, "validation_error", "The request does not match the expected schema.", request, details)


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    return _error(exc.status_code, f"http_{exc.status_code}", str(exc.detail), request)


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error (request %s)", getattr(request.state, "request_id", "?"))
    return _error(500, "internal_error", "Unexpected server error. Quote the request_id when reporting it.", request)


app.include_router(health.router)
app.include_router(chat.router)
app.include_router(history.router)
app.include_router(documents.router)


# ------------------------------------------------------------------ OpenAPI: document the SSE events
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    schema = get_openapi(title=app.title, version=app.version, description=app.description, routes=app.routes)
    try:
        events = TypeAdapter(StreamEvent).json_schema(ref_template="#/components/schemas/{model}")
        components = schema.setdefault("components", {}).setdefault("schemas", {})
        for name, definition in events.pop("$defs", {}).items():
            components.setdefault(name, definition)
        components["StreamEvent"] = events
        responses = schema["paths"]["/api/v1/chat/stream"]["post"]["responses"]
        responses["200"]["content"] = {"text/event-stream": {"schema": {"$ref": "#/components/schemas/StreamEvent"}}}
    except Exception as e:
        logger.warning("Could not document the SSE events in OpenAPI: %s", e)
    app.openapi_schema = schema
    return schema


app.openapi = custom_openapi  # type: ignore[method-assign]  # documented FastAPI pattern
