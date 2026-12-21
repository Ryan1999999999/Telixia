"""GET /api/v1/documents/{doc_id}: provenance of a source PDF (title, dates, page count, SHA-256).

Called by the frontend's source drawer only when the user opens a source, so the SSE stream
stays light. Reads docs.documents (filled at ingestion); a parameterised query, never string formatting.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.database import get_db_session
from ..schemas.chat import DocumentInfo, ErrorResponse

router = APIRouter(tags=["documents"])

_QUERY = text("""
    SELECT doc_id, title, doc_type, source_url, publication_date, n_pages, sha256, ingested_at
    FROM docs.documents
    WHERE doc_id = :doc_id
""")


@router.get("/api/v1/documents/{doc_id}", response_model=DocumentInfo,
            responses={404: {"model": ErrorResponse, "description": "Unknown document"}},
            summary="Provenance of a source document")
async def get_document(doc_id: str, db: AsyncSession = Depends(get_db_session)) -> DocumentInfo:
    row = (await db.execute(_QUERY, {"doc_id": doc_id})).mappings().first()
    if row is None:
        raise HTTPException(status_code=404, detail=f"document '{doc_id}' not found")
    return DocumentInfo(**row)
