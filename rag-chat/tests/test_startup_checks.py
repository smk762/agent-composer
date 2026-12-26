"""The background checks rag-chat starts with: a failure is logged, and shutdown waits for them. No network."""

import asyncio
import unittest
from unittest import mock

from app import main, retrieval


class StartupCheckTests(unittest.IsolatedAsyncioTestCase):
    # pack-agent-composer-d0a9a53ec7
    def _lifespan(self, embedder_status):
        async def no_keys(db):
            return None

        for p in (
            mock.patch.object(retrieval, "embedder_status", embedder_status),
            mock.patch.object(main, "SessionLocal", mock.MagicMock()),
            mock.patch("app.providers.reencrypt_keys.report_unencrypted_keys", no_keys),
        ):
            p.start()
            self.addCleanup(p.stop)
        return main.lifespan(main.app)

    async def test_an_unexpected_failure_is_logged(self) -> None:
        async def broken(**kw):
            raise RuntimeError("bad collection name")

        with self.assertLogs("rag-chat", level="WARNING") as logged:
            async with self._lifespan(broken):
                await asyncio.sleep(0.01)
        self.assertIn("startup embedder check skipped: RuntimeError('bad collection name')", "\n".join(logged.output))

    async def test_shutdown_waits_until_a_cancelled_check_has_unwound(self) -> None:
        events = []

        async def slow(**kw):
            events.append("started")
            try:
                await asyncio.sleep(60)
            finally:
                await asyncio.sleep(0)
                events.append("closed")

        async with self._lifespan(slow):
            await asyncio.sleep(0.01)
        self.assertEqual(events, ["started", "closed"])


if __name__ == "__main__":
    unittest.main()
