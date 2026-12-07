"""Generation routes: uploads are size-capped, and a failure while storing results marks the
generation failed and removes its files. In-memory SQLite, fake provider and media store."""

import asyncio
import io
import unittest
from unittest.mock import patch

from fastapi import HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.models.orm import Generation, MediaAsset
from app.models.schemas import AuthContext, ImageGenerateRequest
from app.providers.base import GeneratedMedia, GenerationResult
from app.routers import generation

AUTH = AuthContext(user_id="u1", via="dev")


def _upload(size: int) -> UploadFile:
    return UploadFile(file=io.BytesIO(b"x" * size), filename="in.png")


class UploadCapTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        p = patch.object(generation, "GENERATION_UPLOAD_MAX_BYTES", 1024, create=True)
        p.start()
        self.addCleanup(p.stop)

    async def test_oversized_edit_image_is_a_413(self) -> None:
        with self.assertRaises(HTTPException) as cm:
            await generation.edit_image(prompt="p", image=_upload(4096), mask=None, provider=None,
                                        model=None, size=None, auth=AUTH, db=None)
        self.assertEqual(cm.exception.status_code, 413)

    async def test_oversized_mask_is_a_413(self) -> None:
        with self.assertRaises(HTTPException) as cm:
            await generation.edit_image(prompt="p", image=_upload(10), mask=_upload(4096), provider=None,
                                        model=None, size=None, auth=AUTH, db=None)
        self.assertEqual(cm.exception.status_code, 413)

    async def test_oversized_video_first_frame_is_a_413(self) -> None:
        with self.assertRaises(HTTPException) as cm:
            await generation.generate_video(prompt="p", image=_upload(4096), provider=None, model=None,
                                            duration=None, aspect_ratio=None, auth=AUTH, db=None)
        self.assertEqual(cm.exception.status_code, 413)


class _FlakyStore:
    """Saves the first item, then fails like a full disk."""

    def __init__(self) -> None:
        self.saved: list[str] = []
        self.deleted: list[str] = []

    def ensure_dirs(self) -> None:
        pass

    def new_path(self, *, user_id, generation_id, filename):
        return f"{user_id}/{generation_id}/{filename}"

    async def write_bytes(self, rel_path, data, *, user_id):
        if self.saved:
            raise OSError(28, "No space left on device")
        self.saved.append(rel_path)

    async def save_bytes(self, data, *, user_id, generation_id, filename):
        path = self.new_path(user_id=user_id, generation_id=generation_id, filename=filename)
        await self.write_bytes(path, data, user_id=user_id)
        return path

    async def delete(self, file_path, *, user_id):
        if file_path in self.saved and file_path.startswith(f"{user_id}/"):  # deleting what was never written is a no-op
            self.deleted.append(file_path)


class _Provider:
    async def generate_image(self, prompt, **kw):
        media = [GeneratedMedia(data=b"png", mime_type="image/png", filename=f"{i}.png") for i in range(2)]
        return GenerationResult(media=media, model="m", provider="fake")


class _GenerationDB(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with self.engine.begin() as conn:
            await conn.run_sync(Generation.__table__.create)
            await conn.run_sync(MediaAsset.__table__.create)
        self.Session = sessionmaker(self.engine, class_=AsyncSession, expire_on_commit=False)
        self.store = _FlakyStore()

        async def get_provider(db, user_id, name):
            return _Provider()

        for p in (
            patch.object(generation, "media_store", self.store),
            patch.object(generation.ProviderRegistry, "get_image_provider", get_provider),
        ):
            p.start()
            self.addCleanup(p.stop)

    async def asyncTearDown(self) -> None:
        await self.engine.dispose()


class StoreFailureTests(_GenerationDB):
    async def test_storage_failure_marks_the_generation_failed_and_cleans_up(self) -> None:
        async with self.Session() as db:
            with self.assertRaises(HTTPException) as cm:
                await generation.generate_image(ImageGenerateRequest(prompt="p", n=2), auth=AUTH, db=db)
        self.assertEqual(cm.exception.status_code, 500)
        async with self.Session() as db:
            gens = (await db.execute(select(Generation))).scalars().all()
            assets = (await db.execute(select(MediaAsset))).scalars().all()
        self.assertEqual([g.status for g in gens], ["failed"])
        self.assertIsNotNone(gens[0].completed_at)
        self.assertIn("No space left", gens[0].error_message)
        self.assertEqual(assets, [])
        self.assertEqual(self.store.deleted, self.store.saved)

    async def test_failed_failure_commit_still_raises_500_and_marks_failed(self) -> None:
        async with self.Session() as db:
            gen = Generation(user_id="u1", provider_name="fake", capability="image", status="running")
            db.add(gen)
            await db.commit()
            gen_id = gen.id

            async def broken_commit():
                raise ConnectionError("connection dropped")

            db.commit = broken_commit  # every commit on this session fails, like a dead connection
            result = await _Provider().generate_image("p")
            with self.assertRaises(HTTPException) as cm:
                await generation._store_results(db, gen, result, user_id="u1", media_type="image")
        self.assertEqual(cm.exception.status_code, 500)
        async with self.Session() as db:
            row = (await db.execute(select(Generation).where(Generation.id == gen_id))).scalar_one()
        self.assertEqual(row.status, "failed")
        self.assertIn("No space left", row.error_message)

    async def test_a_rollback_that_raises_still_deletes_the_files_and_marks_failed(self) -> None:
        async with self.Session() as db:
            gen = await self._running_gen(db)
            gen_id = gen.id

            async def dead_connection():
                raise ConnectionError("connection dropped")

            db.commit = dead_connection  # the connection is gone: commit and rollback both fail
            db.rollback = dead_connection
            result = await _Provider().generate_image("p")
            with self.assertLogs(generation.log, "ERROR") as logs:
                with self.assertRaises(HTTPException) as cm:
                    await generation._store_results(db, gen, result, user_id="u1", media_type="image")
        self.assertEqual(cm.exception.status_code, 500)
        self.assertTrue(any("rollback" in line for line in logs.output))
        row, assets = await self._row(gen_id)
        self.assertEqual((row.status, assets), ("failed", []))
        self.assertTrue(self.store.saved)
        self.assertEqual(self.store.deleted, self.store.saved)

    async def test_cancelling_during_cleanup_waits_for_the_cleanup(self) -> None:
        deleting = asyncio.Event()
        release = asyncio.Event()

        async def slow_delete(file_path, *, user_id):
            deleting.set()
            await release.wait()
            if file_path in self.store.saved:
                self.store.deleted.append(file_path)

        self.store.delete = slow_delete
        async with self.Session() as db:
            gen = await self._running_gen(db)
            gen_id = gen.id
            result = await _Provider().generate_image("p")
            task = asyncio.ensure_future(
                generation._store_results(db, gen, result, user_id="u1", media_type="image"))
            await deleting.wait()
            task.cancel()  # the client goes away while the cleanup is still deleting
            for _ in range(3):
                await asyncio.sleep(0)
            self.assertFalse(task.done())  # still waiting for the cleanup, so the session stays open
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(self.store.deleted, self.store.saved)
        row, assets = await self._row(gen_id)
        self.assertEqual((row.status, assets), ("failed", []))

    async def _running_gen(self, db) -> Generation:
        gen = Generation(user_id="u1", provider_name="fake", capability="image", status="running")
        db.add(gen)
        await db.commit()
        return gen

    async def _row(self, gen_id):
        async with self.Session() as db:
            row = (await db.execute(select(Generation).where(Generation.id == gen_id))).scalar_one()
            assets = (await db.execute(select(MediaAsset))).scalars().all()
        return row, assets

    async def test_a_failure_after_the_commit_keeps_the_stored_media(self) -> None:
        async def write(rel_path, data, *, user_id):
            self.store.saved.append(rel_path)

        self.store.write_bytes = write
        async with self.Session() as db:
            gen = await self._running_gen(db)
            gen_id = gen.id

            async def broken_refresh(obj, *a, **kw):
                raise ConnectionError("pool timeout")

            db.refresh = broken_refresh
            result = await _Provider().generate_image("p")
            # pack-agent-composer-8d9bc6fbd6, pack-agent-composer-87c4d4f239: the refresh's own
            # failure, reported as "completed, read it back later", not as a storage failure.
            with self.assertRaises(HTTPException) as cm:
                await generation._store_results(db, gen, result, user_id="u1", media_type="image")
        self.assertEqual(cm.exception.status_code, 503)
        self.assertIn("completed", cm.exception.detail)
        self.assertIn(f"/api/generations/{gen_id}", cm.exception.detail)
        row, assets = await self._row(gen_id)
        self.assertEqual((row.status, len(assets), self.store.deleted), ("completed", 2, []))

    # pack-agent-composer-87c4d4f239
    async def test_a_landed_commit_whose_assets_cant_be_read_is_not_a_storage_failure(self) -> None:
        self._all_writes_succeed()
        async with self.Session() as db:
            gen = await self._running_gen(db)
            gen_id = gen.id
            real_commit = db.commit

            async def commit_then_drop():
                await real_commit()
                raise ConnectionError("connection dropped")  # landed, but reported an error

            async def unreadable(db, gen_id):
                return None

            db.commit = commit_then_drop
            result = await _Provider().generate_image("p")
            with patch.object(generation, "_committed_assets", unreadable), \
                    self.assertRaises(HTTPException) as cm:
                await generation._store_results(db, gen, result, user_id="u1", media_type="image")
        self.assertEqual(cm.exception.status_code, 503)
        self.assertIn("completed", cm.exception.detail)
        self.assertNotIn("storing its results failed", cm.exception.detail)
        row, assets = await self._row(gen_id)
        self.assertEqual((row.status, len(assets), self.store.deleted), ("completed", 2, []))

    # pack-agent-composer-0e070d68da
    async def test_a_cleanup_that_raises_still_answers_the_store_failure(self) -> None:
        async def broken_mark_failed(*a, **kw):
            raise RuntimeError("database down")

        async with self.Session() as db:
            gen = await self._running_gen(db)
            result = await _Provider().generate_image("p")
            with patch.object(generation, "_mark_failed_after_store_error", broken_mark_failed), \
                    self.assertLogs(generation.log, "ERROR") as logs, \
                    self.assertRaises(HTTPException) as cm:
                await generation._store_results(db, gen, result, user_id="u1", media_type="image")
        self.assertEqual(cm.exception.status_code, 500)
        self.assertTrue(any("database down" in line for line in logs.output))

    # pack-agent-composer-f7b3659362
    async def test_the_failed_session_is_closed_before_the_fresh_retry(self) -> None:
        async with self.Session() as db:
            gen = await self._running_gen(db)
            gen_id = gen.id
            order = []
            real_close = db.close

            async def dead_connection():
                raise ConnectionError("connection dropped")

            async def close():
                order.append("close")
                await real_close()

            db.commit = dead_connection
            db.rollback = dead_connection
            db.close = close
            real_session = generation.AsyncSession

            def fresh_session(*a, **kw):
                order.append("fresh")
                return real_session(*a, **kw)

            with patch.object(generation, "AsyncSession", fresh_session):
                await generation._mark_failed_after_store_error(db, gen, gen_id, "boom")
        self.assertEqual(order[:2], ["close", "fresh"])
        row, _ = await self._row(gen_id)
        self.assertEqual((row.status, row.error_message), ("failed", "boom"))

    async def test_cancellation_while_storing_cleans_up_and_marks_failed(self) -> None:
        async def cancelled_write(rel_path, data, *, user_id):
            if self.store.saved:
                raise asyncio.CancelledError()
            self.store.saved.append(rel_path)

        self.store.write_bytes = cancelled_write
        async with self.Session() as db:
            gen = await self._running_gen(db)
            gen_id = gen.id
            result = await _Provider().generate_image("p")
            with self.assertRaises(asyncio.CancelledError):
                await generation._store_results(db, gen, result, user_id="u1", media_type="image")
        row, assets = await self._row(gen_id)
        self.assertEqual((row.status, assets, self.store.deleted), ("failed", [], self.store.saved))

    async def test_a_write_interrupted_after_it_wrote_is_still_deleted(self) -> None:
        async def write_then_cancelled(rel_path, data, *, user_id):
            self.store.saved.append(rel_path)  # the object is written...
            if len(self.store.saved) == 2:
                raise asyncio.CancelledError()  # ...then the client goes away before the call returns

        self.store.write_bytes = write_then_cancelled
        async with self.Session() as db:
            gen = await self._running_gen(db)
            gen_id = gen.id
            result = await _Provider().generate_image("p")
            with self.assertRaises(asyncio.CancelledError):
                await generation._store_results(db, gen, result, user_id="u1", media_type="image")
        row, assets = await self._row(gen_id)
        self.assertEqual(len(self.store.saved), 2)
        self.assertEqual((row.status, assets, self.store.deleted), ("failed", [], self.store.saved))

    def _all_writes_succeed(self) -> None:
        async def write(rel_path, data, *, user_id):
            self.store.saved.append(rel_path)

        self.store.write_bytes = write

    async def test_a_commit_that_landed_but_raised_keeps_the_media(self) -> None:
        self._all_writes_succeed()
        async with self.Session() as db:
            gen = await self._running_gen(db)
            gen_id = gen.id
            real_commit = db.commit
            calls = []

            async def commit_then_drop():
                calls.append(1)
                await real_commit()
                if len(calls) == 1:  # the COMMIT reached the database; its acknowledgement did not
                    raise ConnectionError("connection dropped")

            db.commit = commit_then_drop
            result = await _Provider().generate_image("p")
            stored = await generation._store_results(db, gen, result, user_id="u1", media_type="image")
        row, assets = await self._row(gen_id)
        self.assertEqual((row.status, len(assets), self.store.deleted), ("completed", 2, []))
        self.assertEqual(sorted(a.file_path for a in stored), sorted(self.store.saved))

    async def test_cancelling_during_the_commit_lets_it_finish_and_keeps_the_media(self) -> None:
        self._all_writes_succeed()
        committing = asyncio.Event()
        release = asyncio.Event()
        async with self.Session() as db:
            gen = await self._running_gen(db)
            gen_id = gen.id
            real_commit = db.commit

            async def slow_commit():
                committing.set()
                await release.wait()
                await real_commit()

            db.commit = slow_commit
            result = await _Provider().generate_image("p")
            task = asyncio.ensure_future(
                generation._store_results(db, gen, result, user_id="u1", media_type="image"))
            await committing.wait()
            task.cancel()  # the client goes away while the COMMIT is in flight
            for _ in range(3):
                await asyncio.sleep(0)
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        row, assets = await self._row(gen_id)
        self.assertEqual((row.status, len(assets), self.store.deleted), ("completed", 2, []))


class LookupProviderTests(_GenerationDB):
    """A KeyError while resolving the provider is a provider error (502), not "not configured"."""

    async def test_keyerror_in_provider_lookup_is_a_502_not_a_400(self) -> None:
        async def get_provider(db, user_id, name):
            return {}["choices"]

        with patch.object(generation.ProviderRegistry, "get_image_provider", get_provider):
            async with self.Session() as db:
                with self.assertRaises(HTTPException) as cm:
                    await generation.generate_image(ImageGenerateRequest(prompt="p"), auth=AUTH, db=db)
        self.assertEqual(cm.exception.status_code, 502)
        self.assertNotIn("choices", cm.exception.detail)


if __name__ == "__main__":
    unittest.main()
