"""Conversation history, paginated (read from PostgreSQL with an async session)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from ..core.database import get_db_session
from ..models.chat import ChatMessage, CitedChunk
from ..schemas.chat import HistoryItem, HistoryPage

router = APIRouter(prefix="/api/v1", tags=["history"])


@router.get("/history", response_model=HistoryPage, summary="Past questions, answers and metrics (newest first)")
async def history(
    limit: int = Query(10, ge=1, le=100, description="Page size"),
    offset: int = Query(0, ge=0, description="Number of items to skip"),
    session_id: str | None = Query(None, max_length=64, description="Only this conversation"),
    db: AsyncSession = Depends(get_db_session),
) -> HistoryPage:
    answer = ChatMessage
    asked = aliased(ChatMessage)
    question = (
        select(asked.content)
        .where(asked.session_id == answer.session_id, asked.role == "user", asked.created_at <= answer.created_at)
        .order_by(asked.created_at.desc())
        .limit(1)
        .correlate(answer)
        .scalar_subquery()
    )
    n_sources = (
        select(func.count(CitedChunk.id)).where(CitedChunk.message_id == answer.id).correlate(answer).scalar_subquery()
    )

    conditions = [answer.role == "assistant"]
    if session_id:
        conditions.append(answer.session_id == session_id)

    total = await db.scalar(select(func.count()).select_from(answer).where(*conditions))
    rows = (
        await db.execute(
            select(answer, question.label("question"), n_sources.label("n_sources"))
            .where(*conditions)
            .order_by(answer.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()

    items = [
        HistoryItem(
            message_id=m.id,
            session_id=m.session_id,
            question=q or "",
            answer=m.content,
            check_status=m.check_status,
            cached=m.cached,
            latency_ms=m.latency_ms,
            ttft_ms=m.ttft_ms,
            n_sources=n or 0,
            created_at=m.created_at,
        )
        for m, q, n in rows
    ]
    return HistoryPage(items=items, total=total or 0, limit=limit, offset=offset)
