"""A real (SQLite file) database for tests of the voice routes."""

import contextlib
import sqlite3
import tempfile
import unittest
from pathlib import Path

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool

from app.db import Base
from app.models import orm  # noqa: F401 registers the tables on Base


class CloneDb:
    def __init__(self, test: unittest.TestCase):
        folder = tempfile.TemporaryDirectory()
        test.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "owners.db"
        engine = sa.create_engine(f"sqlite:///{self.path}")
        Base.metadata.create_all(engine)
        engine.dispose()
        # NullPool: TestClient runs each request in its own event loop, so no connection may outlive one.
        self._async = create_async_engine(f"sqlite+aiosqlite:///{self.path}", poolclass=NullPool)

    async def get_db(self):
        """Overrides ``app.db.get_db``."""
        async with AsyncSession(self._async, expire_on_commit=False) as db:
            yield db

    def _run(self, sql: str, *args) -> list:
        with contextlib.closing(sqlite3.connect(self.path)) as conn, conn:
            return conn.execute(sql, args).fetchall()

    def own(self, engine: str, companion_id: str, user_id: str) -> None:
        self._run("INSERT INTO voice_clone_owners (engine, companion_id, user_id) VALUES (?, ?, ?)",
                  engine, companion_id, user_id)

    def expire_pending(self) -> None:
        self._run("UPDATE voice_clone_owners SET pending_until = '2020-01-01 00:00:00.000000' "
                  "WHERE pending_until IS NOT NULL")

    def owners(self) -> dict:
        return {(e, c): u for e, c, u in self._run("SELECT engine, companion_id, user_id FROM voice_clone_owners")}
