"""Pydantic v2 DTOs: the API contract (validated by pydantic-core, published in OpenAPI / Swagger).

Input:   QueryRequest            (bad input -> automatic HTTP 422)
Output:  QueryResponse           (POST /api/v1/chat/sync)
         StreamEvent             (POST /api/v1/chat/stream, one JSON object per SSE "data:" line)
         HealthCheckResponse, HistoryPage, ErrorResponse

S5 changes (frontend contract):
  - CitationDTO.confidence   relevance 0..1 (calibrated sigmoid of the rerank logit)
  - StatusEvent.step         pipeline stage: "retrieval" or "generation"
  - SourcesEvent.citations   (was "chunks")
  - DoneEvent.total_latency_ms + DoneEvent.usage (LLM token counts)
  - CitationDTO.text + parent_id  full section text shown in the source drawer
  - DocumentInfo              provenance of a PDF (GET /api/v1/documents/{doc_id})
  - DoneEvent.reasoning       reasoning level used by the LLM (adaptive routing) and why
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

DocType = Literal["RC", "CGV", "CGU", "CGA", "CG", "CS", "TARIFS", "ANNEXE", "AUTRE"]
CheckStatus = Literal["ok", "refusal", "no_citation", "invalid_citation", "truncated"]


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ------------------------------------------------------------------ input
class QueryFilters(BaseModel):
    """Optional metadata filters applied to the vector search (Qdrant payload)."""

    model_config = ConfigDict(extra="forbid")

    doc_type: DocType | None = Field(None, description="Only search one document family (RC, CGV, TARIFS...)")
    language: Literal["fr", "en"] | None = Field(None, description="Only search chunks in this language")


class QueryRequest(BaseModel):
    """A question sent to Telixia."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "prompt": "Le forfait 500 Go 5G+ est-il disponible sans engagement ?",
                    "session_id": "demo-session-1",
                    "top_k": 5,
                }
            ]
        },
    )

    session_id: str = Field(
        default_factory=lambda: str(uuid4()),
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_\-]+$",
        description="Conversation id (letters, digits, - and _). Generated if absent.",
    )
    prompt: str = Field(..., min_length=3, max_length=2000, description="The user question (FR or EN)")
    top_k: int = Field(5, ge=1, le=10, description="Number of reranked sources given to the LLM")
    filters: QueryFilters | None = Field(None, description="Optional metadata filters")

    @field_validator("prompt")
    @classmethod
    def not_only_punctuation(cls, value: str) -> str:
        if not any(ch.isalnum() for ch in value):
            raise ValueError("the prompt must contain at least one letter or digit")
        return value


# ------------------------------------------------------------------ output pieces
class CitationDTO(BaseModel):
    """A source given to the LLM; `cited` tells whether the answer refers to it as [n]."""

    model_config = ConfigDict(frozen=True)

    n: int = Field(..., ge=1, description="Number used in the answer: [n]")
    cited: bool = Field(..., description="True if the answer cites [n]")
    doc_id: str | None = None
    parent_id: str | None = Field(None, description="Section (parent chunk) the text comes from")
    title: str | None = Field(None, description="Document title, e.g. '(RC) Forfait 500 Go 5G+'")
    section: str | None = Field(None, description="Section of the document")
    page: int | None = Field(None, ge=1)
    source_url: str | None = None
    rerank_score: float | None = Field(None, description="Cross-encoder relevance score (raw logit, higher = better)")
    confidence: float | None = Field(
        None, ge=0, le=1, description="Relevance 0..1: sigmoid of the calibrated rerank score"
    )
    chunk_ids: list[str] = Field(default_factory=list, description="Qdrant point ids of the chunks used")
    snippet: str | None = Field(None, max_length=500, description="Start of the source text")
    text: str | None = Field(None, description="Full section text given to the LLM (shown in the drawer)")


class CheckDTO(BaseModel):
    """Automatic compliance check of the answer (no LLM involved)."""

    status: CheckStatus
    cited: list[int] = Field(default_factory=list, description="Source numbers cited in the answer")
    invalid: list[int] = Field(default_factory=list, description="Cited numbers that do not exist")


class TimingsDTO(BaseModel):
    """Latency of each pipeline stage, in milliseconds (absent stages are null)."""

    encode: float | None = None
    dense: float | None = None
    bm25: float | None = None
    sparse: float | None = None
    rrf: float | None = None
    rerank: float | None = None
    ttft: float | None = Field(None, description="LLM time to first token")
    generation: float | None = None
    total: float | None = None


class UsageDTO(BaseModel):
    """LLM token counts (completion tokens include Mistral's hidden reasoning tokens)."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class ReasoningDTO(BaseModel):
    """Hidden-reasoning level used for this answer (adaptive routing in the RAG engine)."""

    level: str = Field(..., examples=["none", "low"])
    reason: Literal["fast", "question", "escalated", "fixed"] = Field(
        ...,
        description="fast = simple question; question = comparison/synthesis question; "
        "escalated = fast answer refused, asked again with reasoning; fixed = routing off",
    )


# ------------------------------------------------------------------ SSE events
class StatusEvent(BaseModel):
    type: Literal["status"] = "status"
    step: Literal["retrieval", "generation"] | None = Field(None, description="Pipeline stage")
    message: str = Field(..., examples=["Recherche dans les documents Orange..."])


class SourcesEvent(BaseModel):
    type: Literal["sources"] = "sources"
    citations: list[CitationDTO]


class TokenEvent(BaseModel):
    type: Literal["token"] = "token"
    content: str


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"
    session_id: str
    message_id: str | None = Field(None, description="Id of the stored assistant message")
    answer: str
    sources: list[CitationDTO]
    check: CheckDTO
    cached: bool
    latency_ms: float = Field(..., ge=0, description="Server time from request to last token")
    total_latency_ms: float = Field(..., ge=0, description="Same as latency_ms (name used by the frontend)")
    usage: UsageDTO | None = Field(None, description="LLM token counts (original run if cached)")
    reasoning: ReasoningDTO | None = Field(None, description="Reasoning level used (null for old cached answers)")
    ttft_ms: float | None = Field(None, description="Server time from request to first token")
    timings: TimingsDTO


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str


StreamEvent = Annotated[StatusEvent | SourcesEvent | TokenEvent | DoneEvent | ErrorEvent, Field(discriminator="type")]


# ------------------------------------------------------------------ endpoint responses
class QueryResponse(BaseModel):
    """Full answer of POST /api/v1/chat/sync."""

    session_id: str
    message_id: str | None
    query: str
    response: str
    citations: list[CitationDTO]
    check: CheckDTO
    cached: bool
    latency_ms: float
    timings: TimingsDTO
    timestamp: datetime = Field(default_factory=_now)


class HealthCheckResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    version: str
    services: dict[str, bool] = Field(..., description="postgres, qdrant, llm_configured, models_loaded")
    timestamp: datetime = Field(default_factory=_now)


class HistoryItem(BaseModel):
    message_id: str
    session_id: str
    question: str
    answer: str
    check_status: str | None
    cached: bool
    latency_ms: float | None
    ttft_ms: float | None
    n_sources: int
    created_at: datetime


class HistoryPage(BaseModel):
    items: list[HistoryItem]
    total: int = Field(..., ge=0)
    limit: int
    offset: int


class DocumentInfo(BaseModel):
    """Provenance of a source PDF, read from docs.documents."""

    doc_id: str
    title: str
    doc_type: str | None = None
    source_url: str | None = None
    publication_date: date | None = None
    n_pages: int | None = None
    sha256: str | None = Field(None, description="SHA-256 fingerprint of the PDF file")
    ingested_at: datetime | None = Field(None, description="When the PDF was ingested")


class ErrorResponse(BaseModel):
    """Normalised error body (never a Python traceback)."""

    error: str = Field(..., examples=["validation_error"])
    message: str
    details: list[dict] | None = None
    request_id: str | None = None
