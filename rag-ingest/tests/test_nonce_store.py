"""Replay protection: the SQLite and Redis nonce stores."""

import os
import sqlite3
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("INGEST_NONCE_DB", os.path.join(tempfile.mkdtemp(prefix="ingest-test-"), "nonces.db"))

from app import nonce_store as ns
from app.nonce_store import NonceStore, NonceStoreConfig, RedisNonceStore, RedisNonceStoreConfig

T0 = 1_700_000_000


def _sqlite(ttl: int = 100, denom: int = 0) -> NonceStore:
    path = os.path.join(tempfile.mkdtemp(prefix="nonce-test-"), "n.db")
    return NonceStore(NonceStoreConfig(db_path=path, nonce_ttl_s=ttl, cleanup_chance_denom=denom))


class SqliteNonceStoreTests(unittest.TestCase):
    def test_repeat_is_rejected(self) -> None:
        store = _sqlite()
        store.claim_or_reject("n1", T0)
        with self.assertRaises(ValueError):
            store.claim_or_reject("n1", T0)

    def test_cleanup_failure_does_not_fail_a_committed_claim(self) -> None:
        store = _sqlite(denom=1)  # clean up on every claim
        with mock.patch.object(store, "cleanup", side_effect=sqlite3.OperationalError("database is locked")):
            store.claim_or_reject("n1", T0)  # must not raise
        with self.assertRaises(ValueError):
            store.claim_or_reject("n1", T0)  # and the claim stuck

    def test_future_dated_nonce_outlives_its_first_sighting_ttl(self) -> None:
        # Seen at T0 with ts = T0 + 50 (inside a 50 s skew window): it validates until
        # T0 + 100, so a cleanup at T0 + 101 (TTL 100 after created_at) must keep it.
        store = _sqlite(ttl=100)
        with mock.patch.object(ns.time, "time", return_value=T0):
            store.claim_or_reject("n1", T0 + 50)
        store.cleanup(now=T0 + 101)
        with self.assertRaises(ValueError):
            store.claim_or_reject("n1", T0 + 50)

    def test_cleanup_evicts_once_both_clocks_are_past_the_ttl(self) -> None:
        store = _sqlite(ttl=100)
        with mock.patch.object(ns.time, "time", return_value=T0):
            store.claim_or_reject("n1", T0 + 50)
        self.assertEqual(store.cleanup(now=T0 + 151), 1)

    def test_every_connection_is_closed(self) -> None:
        opened: list = []

        class Tracked(sqlite3.Connection):
            closed = False

            def close(self):
                self.closed = True
                super().close()

        real_connect = sqlite3.connect

        def connect(*a, **k):
            conn = real_connect(*a, factory=Tracked, **k)
            opened.append(conn)
            return conn

        with mock.patch.object(ns.sqlite3, "connect", connect):
            store = _sqlite(denom=1)  # init, claim and cleanup each open one
            store.claim_or_reject("n1", T0)
            with self.assertRaises(ValueError):
                store.claim_or_reject("n1", T0)
        self.assertGreaterEqual(len(opened), 4)
        self.assertTrue(all(c.closed for c in opened))

    def test_cleanup_query_uses_an_index(self) -> None:
        store = _sqlite()
        conn = sqlite3.connect(store._cfg.db_path)
        try:
            plan = " ".join(str(r) for r in conn.execute(
                "EXPLAIN QUERY PLAN DELETE FROM nonces WHERE created_at < ? AND ts < ?", (1, 1)))
            cols = {r[2] for r in conn.execute("PRAGMA index_info('idx_nonces_created_at')")}
        finally:
            conn.close()
        self.assertEqual(cols, {"created_at"})
        self.assertIn("USING INDEX", plan)


class MainTtlTests(unittest.TestCase):
    def test_large_skew_nonce_outlives_the_whole_window(self) -> None:
        # With a 1 h skew, a request stamped now + skew first seen at T0 validates until
        # T0 + 2 h. main's own store must still reject its replay at that moment.
        import subprocess
        import sys

        script = (
            "from unittest import mock\n"
            "import app.main as m, app.nonce_store as ns\n"
            f"T0 = {T0}\n"
            "with mock.patch.object(ns.time, 'time', return_value=T0):\n"
            "    m._nonce_store.claim_or_reject('n1', T0 + m.MAX_SKEW_S)\n"
            # Cleanup and the replay both run with the clock at T0 + 2 * skew, the moment under test,
            # so any time-dependent path in the store (expiry, opportunistic cleanup) sees it too.
            "with mock.patch.object(ns.time, 'time', return_value=T0 + 2 * m.MAX_SKEW_S):\n"
            "    m._nonce_store.cleanup(now=T0 + 2 * m.MAX_SKEW_S)\n"
            "    try:\n"
            "        m._nonce_store.claim_or_reject('n1', T0 + m.MAX_SKEW_S)\n"
            "    except ValueError as e:\n"
            "        print('replay rejected' if 'already used' in str(e) else f'other error: {e}')\n"
        )
        env = {
            **os.environ,
            "INGEST_SHARED_SECRET": "test-only-secret-0123456789abcdef",
            "INGEST_MAX_SKEW_S": "3600",
            "INGEST_NONCE_STORE": "sqlite",
            "INGEST_NONCE_DB": os.path.join(tempfile.mkdtemp(prefix="nonce-test-"), "n.db"),
        }
        r = subprocess.run(
            [sys.executable, "-c", script],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            env=env, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("replay rejected", r.stdout)


class RedisNonceStoreTests(unittest.TestCase):
    def test_expiry_counts_from_the_signed_ts_when_it_is_later(self) -> None:
        store = RedisNonceStore(RedisNonceStoreConfig(redis_url="redis://127.0.0.1:1/0", nonce_ttl_s=100))
        store._r = mock.Mock()
        store._r.set.return_value = True
        with mock.patch.object(ns.time, "time", return_value=T0):
            store.claim_or_reject("n1", T0 + 50)
            store.claim_or_reject("n2", T0 - 50)
        first, second = store._r.set.call_args_list
        self.assertEqual(first.kwargs["exat"], T0 + 150)
        self.assertEqual(second.kwargs["exat"], T0 + 100)
        self.assertTrue(first.kwargs["nx"])


if __name__ == "__main__":
    unittest.main()
