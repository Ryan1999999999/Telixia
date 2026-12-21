"""Database helpers with the engine replaced by doubles (no PostgreSQL needed)."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from tests.conftest import FakeSession


class FakeConnection:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.execute = AsyncMock()
        self.run_sync = AsyncMock()

    async def __aenter__(self):
        if self.fail:
            raise OSError("connection refused")
        return self

    async def __aexit__(self, *exc):
        return False


class FakeEngine:
    def __init__(self, fail: bool = False) -> None:
        self.conn = FakeConnection(fail)

    def connect(self):
        return self.conn

    def begin(self):
        return self.conn


async def test_db_is_up(monkeypatch):
    import app.core.database as db

    monkeypatch.setattr(db, "engine", FakeEngine())
    assert await db.db_is_up() is True
    monkeypatch.setattr(db, "engine", FakeEngine(fail=True))
    assert await db.db_is_up() is False


async def test_init_db_creates_schemas_and_tables(monkeypatch):
    import app.core.database as db

    engine = FakeEngine()
    monkeypatch.setattr(db, "engine", engine)
    await db.init_db()
    sql = [str(call.args[0]) for call in engine.conn.execute.await_args_list]
    assert sql == ["CREATE SCHEMA IF NOT EXISTS chat", "CREATE SCHEMA IF NOT EXISTS audit"]
    engine.conn.run_sync.assert_awaited_once()


async def test_session_dependency_rolls_back_on_error(monkeypatch):
    import app.core.database as db

    session = FakeSession()
    monkeypatch.setattr(db, "AsyncSessionLocal", lambda: session)
    gen = db.get_db_session()
    assert await gen.__anext__() is session
    with pytest.raises(ValueError):
        await gen.athrow(ValueError("request failed"))
    session.rollback.assert_awaited_once()
