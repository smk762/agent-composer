"""A generation or media asset is readable by its owner only; anyone else gets the 404 an unknown id gets
(pack-agent-composer-740625a5a0). Drives the routes, with in-memory SQLite."""

import tempfile
import unittest
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.auth import require_user
from app.db import get_db
from app.models.orm import Generation, MediaAsset
from app.models.schemas import AuthContext
from app.routers import media


class MediaOwnershipTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
        self.addAsyncCleanup(engine.dispose)
        async with engine.begin() as conn:
            await conn.run_sync(Generation.__table__.create)
            await conn.run_sync(MediaAsset.__table__.create)
        session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        async with session() as db:
            db.add(Generation(id="g1", user_id="alice", provider_name="p", capability="image", status="completed"))
            db.add(MediaAsset(id="m1", generation_id="g1", user_id="alice", media_type="image",
                              mime_type="image/png", filename="a.png", file_path="alice/g1/a.png"))
            for aid, mime in (("m2", "text/html"), ("m3", "image/svg+xml"), ("m4", "video/mp4")):
                db.add(MediaAsset(id=aid, generation_id="g1", user_id="alice", media_type="image",
                                  mime_type=mime, filename='a"\r\né.png', file_path=f"alice/g1/{aid}"))
            await db.commit()

        async def db_override():
            async with session() as db:
                yield db

        self.user = "alice"
        app = FastAPI()
        app.include_router(media.router)
        app.dependency_overrides[get_db] = db_override
        app.dependency_overrides[require_user] = lambda: AuthContext(user_id=self.user, via="apikey")
        self.client = TestClient(app)
        self.store = mock.Mock(resolve_path=mock.Mock(return_value=None), read_bytes=mock.AsyncMock(return_value=b"png"))
        patcher = mock.patch.object(media, "media_store", self.store)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_the_owner_reads_both(self) -> None:
        self.assertEqual(self.client.get("/api/generations/g1").json()["id"], "g1")
        self.assertEqual(self.client.get("/api/media/m1").content, b"png")

    async def test_no_asset_can_open_as_a_page(self) -> None:
        # A row's type may be what a user-chosen model sent; served inline as HTML it would run with the user's session.
        with tempfile.NamedTemporaryFile() as file:
            for backend, path in (("minio", None), ("local", file.name)):
                self.store.resolve_path.return_value = path
                for aid, served in (("m1", "image/png"), ("m2", "application/octet-stream"),
                                    ("m3", "application/octet-stream"), ("m4", "video/mp4")):
                    with self.subTest(backend=backend, asset=aid):
                        r = self.client.get(f"/api/media/{aid}")
                        self.assertEqual((r.status_code, r.headers["content-type"]), (200, served))
                        self.assertEqual(r.headers["x-content-type-options"], "nosniff")
                        self.assertTrue(r.headers["content-disposition"].startswith("attachment;"))

    async def test_another_user_gets_the_404_of_an_unknown_id(self) -> None:
        self.user = "mallory"
        for path, unknown in (("/api/generations/g1", "/api/generations/nope"), ("/api/media/m1", "/api/media/nope")):
            with self.subTest(path=path):
                theirs, missing = self.client.get(path), self.client.get(unknown)
                self.assertEqual(theirs.status_code, 404)
                self.assertEqual(theirs.json(), missing.json())
        self.store.read_bytes.assert_not_called()
        self.assertEqual(self.client.get("/api/generations").json(), [])


if __name__ == "__main__":
    unittest.main()
