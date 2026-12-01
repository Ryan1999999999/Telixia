"""Step 4.3 check: DTO validation + async persistence, without starting the API.

    cd backend
    python -m scripts.check_db

1. validates a good and three bad QueryRequest (what FastAPI will turn into HTTP 422);
2. creates the chat / audit tables (asyncpg + SQLAlchemy 2.0 async);
3. writes a test conversation (session, question, answer, cited chunk, LLM audit) and reads it back.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # backend/ on the path

from pydantic import ValidationError  # noqa: E402
from sqlalchemy import func, select  # noqa: E402

from app.core.database import AsyncSessionLocal, engine, init_db  # noqa: E402
from app.models.chat import ChatMessage, ChatSession, CitedChunk, LlmCall  # noqa: E402
from app.schemas.chat import QueryRequest  # noqa: E402


def check_dtos() -> None:
    ok = QueryRequest(prompt="  Le forfait 500 Go 5G+ est-il sans engagement ?  ", session_id="test-123")
    print(f"DTO OK      prompt stripped: {ok.prompt!r} | top_k {ok.top_k}")
    for bad in ({"prompt": "   "}, {"prompt": "ok", "top_k": 50}, {"prompt": "Bonjour ?", "foo": 1}):
        try:
            QueryRequest(**bad)
            print(f"DTO ERROR   {bad} was accepted")
        except ValidationError as e:
            print(f"DTO 422     {bad} -> {e.errors()[0]['type']}: {e.errors()[0]['msg']}")


async def check_db() -> None:
    await init_db()
    print("DB          schemas chat + audit and tables created (or already there)")
    async with AsyncSessionLocal() as db:
        async with db.begin():                                  # one transaction, committed at the end
            session = ChatSession(id="check-db-test", title="check_db.py")
            await db.merge(session)
            q = ChatMessage(session_id="check-db-test", role="user", content="Question de test ?")
            a = ChatMessage(session_id="check-db-test", role="assistant", content="Reponse de test [1].",
                            check_status="ok", latency_ms=1234.5, ttft_ms=800.0, timings={"encode": 300.0})
            a.cited_chunks.append(CitedChunk(rank=1, cited=True, title="(RC) Test", section="Prix",
                                             chunk_ids=["abc"], rerank_score=9.5))
            db.add_all([q, a])
            await db.flush()
            db.add(LlmCall(message_id=a.id, provider="nvidia", model="test", prompt_tokens=10,
                           completion_tokens=5))
        n_msg = await db.scalar(select(func.count()).select_from(ChatMessage)
                                .where(ChatMessage.session_id == "check-db-test"))
        n_cit = await db.scalar(select(func.count()).select_from(CitedChunk))
        print(f"DB          written and read back: {n_msg} messages in session 'check-db-test', "
              f"{n_cit} cited chunk(s) in total")
    await engine.dispose()


if __name__ == "__main__":
    check_dtos()
    asyncio.run(check_db())