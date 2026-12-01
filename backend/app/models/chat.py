"""SQLAlchemy 2.0 models: conversations, messages, cited chunks and LLM audit log.

    chat.chat_sessions   one conversation (session_id sent by the client)
    chat.chat_messages   each user question and each assistant answer (+ latency, check status)
    chat.cited_chunks    the sources given to the LLM for an answer, and whether they were cited
    audit.llm_calls      model used, tokens consumed, estimated cost (governance)
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ..core.database import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid4())


class ChatSession(Base):
    __tablename__ = "chat_sessions"
    __table_args__ = {"schema": "chat"}

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    title: Mapped[str | None] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)

    messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="session", cascade="all, delete-orphan", order_by="ChatMessage.created_at")


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    __table_args__ = {"schema": "chat"}

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("chat.chat_sessions.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(20))                    # 'user' | 'assistant'
    content: Mapped[str] = mapped_column(Text)
    language: Mapped[str | None] = mapped_column(String(8))
    check_status: Mapped[str | None] = mapped_column(String(32))      # ok, refusal, no_citation...
    cached: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    ttft_ms: Mapped[float | None] = mapped_column(Float)
    timings: Mapped[dict | None] = mapped_column(JSON)                  # latency of every stage
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)

    session: Mapped[ChatSession] = relationship(back_populates="messages")
    cited_chunks: Mapped[list["CitedChunk"]] = relationship(
        back_populates="message", cascade="all, delete-orphan", order_by="CitedChunk.rank")


class CitedChunk(Base):
    __tablename__ = "cited_chunks"
    __table_args__ = {"schema": "chat"}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    message_id: Mapped[str] = mapped_column(
        ForeignKey("chat.chat_messages.id", ondelete="CASCADE"), index=True)
    rank: Mapped[int] = mapped_column(Integer)                          # [n] in the answer
    cited: Mapped[bool] = mapped_column(Boolean, default=False)         # did the answer cite [n]?
    chunk_ids: Mapped[list | None] = mapped_column(JSON)                # Qdrant point ids
    doc_id: Mapped[str | None] = mapped_column(String(255))
    title: Mapped[str | None] = mapped_column(String(500))
    section: Mapped[str | None] = mapped_column(String(500))
    page: Mapped[int | None] = mapped_column(Integer)
    source_url: Mapped[str | None] = mapped_column(Text)
    rerank_score: Mapped[float | None] = mapped_column(Float)
    snippet: Mapped[str | None] = mapped_column(Text)

    message: Mapped[ChatMessage] = relationship(back_populates="cited_chunks")


class LlmCall(Base):
    __tablename__ = "llm_calls"
    __table_args__ = {"schema": "audit"}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    message_id: Mapped[str] = mapped_column(
        ForeignKey("chat.chat_messages.id", ondelete="CASCADE"), index=True)
    provider: Mapped[str | None] = mapped_column(String(64))
    model: Mapped[str | None] = mapped_column(String(255))
    prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    completion_tokens: Mapped[int | None] = mapped_column(Integer)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)  # free tier: 0
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)