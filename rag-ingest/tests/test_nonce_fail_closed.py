"""INGEST_NONCE_STORE=redis with Redis down fails closed unless the SQLite fallback is opted into."""

import os
import tempfile
import time
import unittest
from unittest import mock

os.environ.setdefault("INGEST_NONCE_DB", os.path.join(tempfile.mkdtemp(prefix="ingest-test-"), "nonces.db"))

from app.nonce_store import NonceStore, RedisNonceStore


class UnreachableRedisTests(unittest.TestCase):
    """INGEST_NONCE_STORE=redis with Redis down fails closed unless the fallback is opted into."""

    def setUp(self) -> None:
        with mock.patch.dict("os.environ", {"INGEST_SHARED_SECRET": "test-only-secret-0123456789abcdef"}):
            from app import main
        self.main = main
        self.patches = [
            mock.patch.object(main, "NONCE_STORE_BACKEND", "redis"),
            mock.patch.object(main, "INGEST_REDIS_URL", "redis://127.0.0.1:1/0"),  # nothing listens
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in self.patches])

    def test_no_silent_downgrade_to_sqlite(self) -> None:
        store, backend = self.main._build_nonce_store()
        self.assertIsInstance(store, RedisNonceStore)
        self.assertEqual(backend, "redis")

    def test_signed_requests_are_refused_and_health_is_503(self) -> None:
        from fastapi import HTTPException
        from fastapi.testclient import TestClient

        store, backend = self.main._build_nonce_store()
        ts, nonce, body = str(int(time.time())), "abc", b"{}"
        with mock.patch.object(self.main, "_nonce_store", store), \
                mock.patch.object(self.main, "NONCE_BACKEND", backend):
            with self.assertRaises(HTTPException) as ctx:
                self.main.verify_signature(ts, nonce, self.main.sign_body(ts, nonce, body), body)
            self.assertEqual(ctx.exception.status_code, 503)
            r = TestClient(self.main.app).get("/health")
        self.assertEqual(r.status_code, 503)
        self.assertFalse(r.json()["ok"])

    def test_explicit_opt_in_keeps_the_sqlite_fallback(self) -> None:
        with mock.patch.object(self.main, "NONCE_ALLOW_SQLITE_FALLBACK", True, create=True):
            store, backend = self.main._build_nonce_store()
        self.assertIsInstance(store, NonceStore)
        self.assertEqual(backend, "sqlite-fallback")


    def test_the_dropped_redis_client_is_closed_on_fallback(self) -> None:
        # pack-agent-composer-3ad3707951: the Redis store was dropped with its pool still open.
        import redis

        with mock.patch.object(self.main, "NONCE_ALLOW_SQLITE_FALLBACK", True, create=True), \
                mock.patch.object(redis.Redis, "close", autospec=True) as close:
            self.main._build_nonce_store()
        close.assert_called_once()

    def test_redis_construction_error_triggers_fallback_or_fail_closed(self) -> None:
        with mock.patch("app.main.RedisNonceStore", side_effect=ValueError("bad config")), \
                mock.patch.object(self.main, "NONCE_ALLOW_SQLITE_FALLBACK", True, create=True):
            store, backend = self.main._build_nonce_store()
            self.assertIsInstance(store, NonceStore)
            self.assertEqual(backend, "sqlite-fallback")

    def test_constructor_failure_without_fallback_fails_closed(self) -> None:
        # pack-agent-composer-87e95858e6: RedisNonceStore() raising used to leave
        # _build_nonce_store returning None, so startup unpacked a TypeError.
        self._assert_constructor_failure_fails_closed("ctor-fail")

    def test_redis_construction_error_without_fallback_fails_closed(self) -> None:
        self._assert_constructor_failure_fails_closed("abc-ctor-fail")

    def _assert_constructor_failure_fails_closed(self, nonce: str) -> None:
        from fastapi import HTTPException
        from fastapi.testclient import TestClient

        with mock.patch("app.main.RedisNonceStore", side_effect=ValueError("bad redis url")), \
                mock.patch.object(self.main, "NONCE_ALLOW_SQLITE_FALLBACK", False, create=True):
            store, backend = self.main._build_nonce_store()
        self.assertIsNotNone(store)
        self.assertIsInstance(store, self.main._UnavailableNonceStore)
        # Not a recoverable Redis client (that path stays "redis") and not a sqlite downgrade.
        self.assertEqual(backend, "redis-unavailable")
        ts, body = str(int(time.time())), b"{}"
        with mock.patch.object(self.main, "_nonce_store", store), \
                mock.patch.object(self.main, "NONCE_BACKEND", backend):
            with self.assertRaises(HTTPException) as ctx:
                self.main.verify_signature(ts, nonce, self.main.sign_body(ts, nonce, body), body)
            self.assertEqual(ctx.exception.status_code, 503)
            r = TestClient(self.main.app).get("/health")
        self.assertEqual(r.status_code, 503)
        self.assertFalse(r.json()["ok"])




if __name__ == "__main__":
    unittest.main()
