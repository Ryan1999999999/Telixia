"""Asynchronous PostgreSQL access: SQLAlchemy 2.0 + asyncpg (non-blocking for the event loop).

    engine            one connection pool for the whole process (created at import, opened lazily)
    AsyncSessionLocal session factory
    get_db_session    FastAPI dependency (Depends): one session per request, always closed
    init_db           creates the 'chat' schema and the tables if they do not exist (lifespan)
"""

from __future__ import annotations

from typing import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from .config import get_api_settings


class Base(DeclarativeBase):
    pass


engine: AsyncEngine = create_async_engine(
    get_api_settings().database_url,
    echo=False,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,          # drops dead connections (e.g. after a Postgres restart)
)

AsyncSessionLocal = async_sessionmaker(bind=engine, class_=AsyncSession,
                                       expire_on_commit=False, autoflush=False)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency: an independent session per request, rolled back on error, always closed."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def init_db() -> None:
    from ..models import chat  # noqa: F401  (registers the tables on Base.metadata)

    async with engine.begin() as conn:
        await conn.execute(text("CREATE SCHEMA IF NOT EXISTS chat"))
        await conn.execute(text("CREATE SCHEMA IF NOT EXISTS audit"))
        await conn.run_sync(Base.metadata.create_all)


async def db_is_up() -> bool:
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False