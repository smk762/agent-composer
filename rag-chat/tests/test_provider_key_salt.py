"""Provider keys get a per-record PBKDF2 salt (v2); keys written under the old static salt
stay readable and can be rewritten (pack-agent-composer-7610076aaa). No network."""

import asyncio
import base64
import os
import unittest
from collections import OrderedDict
from unittest import mock

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.models.orm import ProviderConfig
from app.providers import _crypto
from app.providers._crypto import decrypt_value, encrypt_value

PASS = "correct horse battery staple"


def _env(**values):
    clean = {k: v for k, v in os.environ.items() if k != "PROVIDER_ENCRYPTION_KEY"}
    clean.update(values)
    return mock.patch.dict(os.environ, clean, clear=True)


class _Fresh(unittest.TestCase):
    def setUp(self) -> None:
        for name, value in (("_FERNET", None), ("_FERNET_FOR", None), ("_V2_FERNETS", OrderedDict())):
            p = mock.patch.object(_crypto, name, value)
            p.start()
            self.addCleanup(p.stop)
        e = _env(PROVIDER_ENCRYPTION_KEY=PASS)
        e.start()
        self.addCleanup(e.stop)


def _legacy_token(plaintext: str, passphrase: str = PASS) -> str:
    """A token as written before v2: a bare Fernet token under the static salt."""
    return _crypto._derive(passphrase, b"rag-chat-provider-keys").encrypt(plaintext.encode()).decode()


class PerRecordSaltTests(_Fresh):
    def test_each_token_gets_its_own_salt(self) -> None:
        a, b = encrypt_value("sk-secret"), encrypt_value("sk-secret")
        self.assertTrue(a.startswith("v2:") and b.startswith("v2:"), (a[:8], b[:8]))
        salt_a, salt_b = a.split(":")[1], b.split(":")[1]
        self.assertNotEqual(salt_a, salt_b)
        self.assertEqual(len(base64.urlsafe_b64decode(salt_a)), 16)
        self.assertEqual((decrypt_value(a), decrypt_value(b)), ("sk-secret", "sk-secret"))

    def test_a_static_salt_token_still_reads(self) -> None:
        token = _legacy_token("sk-old")
        self.assertTrue(token.startswith("gAAAAA"))
        self.assertFalse(_crypto.is_current(token))
        self.assertEqual(decrypt_value(token), "sk-old")

    def test_wrong_passphrase_reads_nothing(self) -> None:
        token = encrypt_value("sk-secret")
        with _env(PROVIDER_ENCRYPTION_KEY="another passphrase"):
            self.assertIsNone(decrypt_value(token))
        with _env():
            self.assertIsNone(decrypt_value(token))

    def test_a_malformed_v2_token_is_none_not_an_error(self) -> None:
        good = encrypt_value("sk-secret")
        _, salt, fernet = good.split(":")
        for bad in ("v2:", "v2:!!!:" + fernet, "v2:" + salt, "v2:" + salt + ":",
                    "v2:" + base64.urlsafe_b64encode(b"short").decode() + ":" + fernet,
                    "v2:" + salt + ":gAAAAAgarbage"):
            with self.subTest(bad=bad[:20]):
                self.assertIsNone(decrypt_value(bad))

    def test_the_derived_key_is_cached_per_salt(self) -> None:
        token = encrypt_value("sk-secret")
        _crypto._V2_FERNETS.clear()
        with mock.patch.object(_crypto, "_derive", wraps=_crypto._derive) as derive:
            for _ in range(3):
                self.assertEqual(decrypt_value(token), "sk-secret")
        self.assertEqual(derive.call_count, 1)

    def test_the_cache_is_bounded(self) -> None:
        with mock.patch.object(_crypto, "_V2_CACHE_MAX", 2):
            for _ in range(4):
                encrypt_value("x")
            self.assertEqual(len(_crypto._V2_FERNETS), 2)


class ReencryptTests(_Fresh, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with self.engine.begin() as conn:
            await conn.run_sync(ProviderConfig.__table__.create)
        self.Session = sessionmaker(self.engine, class_=AsyncSession, expire_on_commit=False)
        self.rows = {
            "legacy": _legacy_token("sk-legacy"),
            "plain": "plain:" + base64.urlsafe_b64encode(b"sk-plain").decode(),
            "base64": base64.urlsafe_b64encode(b"sk-base64").decode(),
            "current": encrypt_value("sk-current"),
            "unreadable": _legacy_token("sk-other", passphrase="someone else's passphrase"),
        }
        async with self.Session() as db:
            for name, token in self.rows.items():
                db.add(ProviderConfig(user_id="u1", provider_name=name, encrypted_api_key=token))
            db.add(ProviderConfig(user_id="u1", provider_name="nokey", encrypted_api_key=None))
            await db.commit()

    async def asyncTearDown(self) -> None:
        await self.engine.dispose()

    async def _stored(self) -> dict:
        async with self.Session() as db:
            rows = (await db.execute(select(ProviderConfig))).scalars().all()
        return {r.provider_name: r.encrypted_api_key for r in rows}

    async def test_dry_run_counts_and_writes_nothing(self) -> None:
        from app.providers.reencrypt_keys import reencrypt

        async with self.Session() as db:
            c = await reencrypt(db, apply=False)
        self.assertEqual((c.rewritten, c.current, c.unreadable), (3, 1, 1))
        stored = await self._stored()
        self.assertEqual({k: stored[k] for k in self.rows}, self.rows)

    async def test_startup_says_how_many_keys_are_unencrypted(self) -> None:
        from app.providers.reencrypt_keys import reencrypt, report_unencrypted_keys

        async with self.Session() as db:
            with self.assertLogs("rag-chat.crypto", level="ERROR") as logged:
                self.assertEqual(await report_unencrypted_keys(db), 2)
            self.assertIn("2 stored provider API key(s) are not encrypted", logged.output[0])
            await reencrypt(db, apply=True)
            with self.assertNoLogs("rag-chat.crypto", level="ERROR"):
                self.assertEqual(await report_unencrypted_keys(db), 0)

    async def test_startup_runs_the_check_and_survives_a_database_that_is_down(self) -> None:
        from app import main, retrieval

        async def embedder_ok(**kw):
            return {}

        def down():
            raise OSError("no database")

        for session, said in ((self.Session, "2 stored provider API key(s)"), (down, "check skipped")):
            with mock.patch.object(main, "SessionLocal", session), \
                    mock.patch.object(retrieval, "embedder_status", embedder_ok), \
                    self.assertLogs("rag-chat", level="WARNING") as logged:
                async with main.lifespan(main.app):
                    for _ in range(200):
                        if any(said in line for line in logged.output):
                            break
                        await asyncio.sleep(0.01)
            self.assertIn(said, "\n".join(logged.output))

    async def test_apply_rewrites_old_rows_as_v2_and_leaves_unreadable_ones(self) -> None:
        from app.providers.reencrypt_keys import reencrypt

        async with self.Session() as db:
            c = await reencrypt(db, apply=True)
        self.assertEqual((c.rewritten, c.current, c.unreadable), (3, 1, 1))
        stored = await self._stored()
        for name, plaintext in (("legacy", "sk-legacy"), ("plain", "sk-plain"), ("base64", "sk-base64")):
            self.assertTrue(stored[name].startswith("v2:"), name)
            self.assertEqual(decrypt_value(stored[name]), plaintext)
        self.assertEqual(stored["current"], self.rows["current"])
        self.assertEqual(stored["unreadable"], self.rows["unreadable"])
        self.assertIsNone(stored["nokey"])


    async def test_rows_are_locked_while_rewritten(self) -> None:
        # pack-agent-composer-d44ce69c65: an unlocked read lets a key saved during the run be overwritten
        # with the stale plaintext. sqlite drops FOR UPDATE, so check the statement as Postgres runs it.
        from sqlalchemy.dialects import postgresql

        from app.providers.reencrypt_keys import reencrypt

        seen = []
        async with self.Session() as db:
            real = db.execute

            async def spy(stmt, *a, **kw):
                seen.append(str(stmt.compile(dialect=postgresql.dialect())))
                return await real(stmt, *a, **kw)

            with mock.patch.object(db, "execute", spy):
                await reencrypt(db, apply=False)
        self.assertTrue(seen)
        self.assertIn("FOR UPDATE", seen[0])


if __name__ == "__main__":
    unittest.main()
