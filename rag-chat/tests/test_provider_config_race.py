"""Two configure requests for one (user, provider) at once leave one row, and both succeed; the migration that
enforces it keeps the most recently updated of existing duplicates."""

import asyncio
import importlib.util
import re
import tempfile
import unittest
from pathlib import Path

import httpx
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from fastapi import FastAPI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.auth import require_user
from app.db import Base, get_db
from app.models.orm import ProviderConfig
from app.models.schemas import AuthContext
from app.routers import providers


class ConcurrentConfigureTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_first_time_saves_leave_one_row(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp.name}/db.sqlite")
        self.addAsyncCleanup(engine.dispose)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        looked = 0
        both_looked = asyncio.Event()

        class _Session(AsyncSession):
            async def execute(self, *args, **kwargs):
                nonlocal looked
                result = await super().execute(*args, **kwargs)
                looked += 1
                if looked >= 2:
                    both_looked.set()
                await both_looked.wait()  # neither request writes until both have seen no row
                return result

        sessions = sessionmaker(engine, class_=_Session, expire_on_commit=False)

        async def db():
            async with sessions() as session:
                yield session

        app = FastAPI()
        app.include_router(providers.router)
        app.dependency_overrides[get_db] = db
        app.dependency_overrides[require_user] = lambda: AuthContext(user_id="u1", via="dev")
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        url = f"{providers.router.prefix}/openai/configure"
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            answers = await asyncio.wait_for(
                asyncio.gather(*(client.post(url, json={"settings": {"n": n}}) for n in (1, 2))), 20
            )

        self.assertEqual([r.status_code for r in answers], [200, 200], [r.text for r in answers])
        async with AsyncSession(engine) as session:
            rows = (await session.execute(select(ProviderConfig))).scalars().all()
        self.assertEqual(len(rows), 1)


class UniqueMigrationTests(unittest.TestCase):
    def test_duplicates_are_reduced_to_the_latest_and_refused_afterwards(self) -> None:
        path = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "0006_provider_config_unique.py"
        spec = importlib.util.spec_from_file_location("migration_0006", path)
        migration = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(migration)
        insert = sa.text("INSERT INTO provider_configs VALUES (:id, :user, :name, :updated)")
        with sa.create_engine("sqlite://").connect() as conn:
            conn.execute(sa.text(
                "CREATE TABLE provider_configs (id TEXT PRIMARY KEY, user_id TEXT, provider_name TEXT, updated_at TEXT)"
            ))
            for row in (("old", "u1", "openai", "2026-01-01"), ("new", "u1", "openai", "2026-02-01"),
                        ("other-user", "u2", "openai", "2026-01-01"), ("other-provider", "u1", "replicate", "2026-01-01")):
                conn.execute(insert, dict(zip(("id", "user", "name", "updated"), row, strict=True)))
            with Operations.context(MigrationContext.configure(conn)):
                migration.upgrade()
            kept = sorted(conn.execute(sa.text("SELECT id FROM provider_configs")).scalars())
            self.assertEqual(kept, ["new", "other-provider", "other-user"])
            with self.assertRaises(sa.exc.IntegrityError):
                conn.execute(insert, {"id": "again", "user": "u1", "name": "openai", "updated": "2026-03-01"})

    def test_dedup_keeps_real_timestamp_over_null_and_uses_nulls_last(self) -> None:
        # pack-agent-composer-55319f4833: PostgreSQL sorts NULLs FIRST on DESC unless NULLS LAST is explicit.
        # SQLite's default is the opposite, so PostgreSQL's is written into every DESC that doesn't say.
        path = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "0006_provider_config_unique.py"
        spec = importlib.util.spec_from_file_location("migration_0006_nulls", path)
        migration = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(migration)
        insert = sa.text("INSERT INTO provider_configs VALUES (:id, :user, :name, :updated)")
        executed_sql: list[str] = []

        def as_postgresql(_conn, _cursor, statement, parameters, _context, _executemany):
            statement = re.sub(r"\bDESC\b(?!\s+NULLS\b)", "DESC NULLS FIRST", statement, flags=re.I)
            executed_sql.append(statement)
            return statement, parameters

        engine = sa.create_engine("sqlite://")
        sa.event.listen(engine, "before_cursor_execute", as_postgresql, retval=True)
        with engine.connect() as conn:
            conn.execute(sa.text(
                "CREATE TABLE provider_configs (id TEXT PRIMARY KEY, user_id TEXT, provider_name TEXT, updated_at TEXT)"
            ))
            for row in (
                ("z-null", "u1", "openai", None),
                ("a-real", "u1", "openai", "2026-01-01"),
            ):
                conn.execute(insert, dict(zip(("id", "user", "name", "updated"), row, strict=True)))
            with Operations.context(MigrationContext.configure(conn)):
                migration.upgrade()
            kept = conn.execute(sa.text("SELECT id FROM provider_configs")).scalars().all()
            self.assertEqual(kept, ["a-real"])
        delete_sql = [s for s in executed_sql if re.search(r"\bDELETE\b.*\bprovider_configs\b", s, re.I | re.S)]
        self.assertEqual(len(delete_sql), 1)
        self.assertRegex(delete_sql[0], re.compile(r"ORDER\s+BY\s+updated_at\s+DESC\s+NULLS\s+LAST\b", re.I))


if __name__ == "__main__":
    unittest.main()
