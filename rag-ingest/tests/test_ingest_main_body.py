"""rag-ingest main: signed-body shape checks, redis URL redaction, the ingest UI."""

import json
import os
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("INGEST_NONCE_DB", os.path.join(tempfile.mkdtemp(prefix="ingest-test-"), "nonces.db"))

with mock.patch.dict("os.environ", {"INGEST_SHARED_SECRET": "test-only-secret-0123456789abcdef"}):
    from app import main  # main refuses to import without a secret

from fastapi.testclient import TestClient

HEADERS = {"X-Timestamp": "1", "X-Nonce": "n", "X-Signature": "s", "Content-Type": "application/json"}


class SignedBodyShapeTests(unittest.TestCase):
    def _post(self, body: bytes, require_encryption: bool = False):
        with mock.patch.object(main, "verify_signature", lambda *a, **k: None), \
                mock.patch.object(main, "REQUIRE_ENCRYPTION", require_encryption), \
                mock.patch.object(main, "ingest_docs") as ingest:
            r = TestClient(main.app).post("/ingest", content=body, headers=HEADERS)
        ingest.assert_not_called()
        return r

    def test_non_object_bodies_are_400(self) -> None:
        for body in (b"1", b"true", b"null", b"[1, 2]", b'"token"'):
            for enc in (False, True):
                with self.subTest(body=body, require_encryption=enc):
                    r = self._post(body, enc)
                    self.assertEqual(r.status_code, 400, r.text)
                    self.assertIn("JSON object", r.text)

    def test_envelope_holding_a_non_object_is_400(self) -> None:
        from cryptography.fernet import Fernet

        f = Fernet(Fernet.generate_key())
        body = json.dumps({"token": f.encrypt(b"[1, 2]").decode()}).encode()
        with mock.patch.object(main, "_fernet", lambda: f):
            r = self._post(body)
        self.assertEqual(r.status_code, 400, r.text)


class SecretCheckTests(unittest.TestCase):
    def _import_with(self, secret: str):
        import subprocess
        import sys

        env = {**os.environ, "INGEST_SHARED_SECRET": secret}
        return subprocess.run(
            [sys.executable, "-c", "import app.main"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            env=env, capture_output=True, text=True, timeout=120,
        )

    def test_short_secret_refuses_to_start(self) -> None:
        # pack-agent-composer-595b2fedc4: 16 hex characters (64 bits) used to pass.
        for secret in ("short", "0123456789abcdef", "f" * 31):
            with self.subTest(secret=secret):
                r = self._import_with(secret)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("at least 32 characters", r.stderr)

    def test_empty_secret_refuses_to_start(self) -> None:
        r = self._import_with("")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("INGEST_SHARED_SECRET is required", r.stderr)


class RedactedTests(unittest.TestCase):
    def test_password_is_masked(self) -> None:
        self.assertEqual(main._redacted("redis://:secret@host:6379/0"), "redis://:***@host:6379/0")

    def test_malformed_url_with_password_fails_closed(self) -> None:
        for url in ("redis://:secret@host:abc/0", "redis://:secret@host:99999/0"):
            with self.subTest(url=url):
                self.assertNotIn("secret", main._redacted(url))

    # pack-agent-composer-3badbf5807
    def test_password_with_unescaped_delimiter_fails_closed(self) -> None:
        for url in ("redis://:abc/def@host:6379/0", "redis://:abc#def@host:6379/0",
                    "redis://:abc?def@host:6379/0", "redis://user:abc/def@host:6379/0"):
            with self.subTest(url=url):
                out = main._redacted(url)
                self.assertNotIn("abc", out)
                self.assertNotIn("def", out)

    def test_url_without_password_is_unchanged(self) -> None:
        self.assertEqual(main._redacted("redis://host:6379/0"), "redis://host:6379/0")


class NoBrowserIngestFormTests(unittest.TestCase):
    def test_no_page_asks_for_the_shared_secret(self) -> None:
        # Signing in the browser meant typing INGEST_SHARED_SECRET into a page any script on
        # the origin could read; the form is gone, ingest is signed by API clients only.
        client = TestClient(main.app)
        self.assertEqual(client.get("/ui/ingest").status_code, 404)
        for route in main.app.routes:
            self.assertFalse(getattr(route, "path", "").startswith("/ui"), route)


if __name__ == "__main__":
    unittest.main()


class NonAsciiSignatureTests(unittest.TestCase):
    def test_a_non_ascii_signature_is_a_401_not_a_500(self) -> None:
        import time

        headers = {
            "X-Timestamp": str(int(time.time())), "X-Nonce": "non-ascii-sig",
            "X-Signature": ("é" * 64).encode("latin-1"), "Content-Type": "application/json",
        }
        with mock.patch.object(main, "ingest_docs") as ingest:
            r = TestClient(main.app, raise_server_exceptions=False).post("/ingest", content=b"{}", headers=headers)
        ingest.assert_not_called()
        self.assertEqual(r.status_code, 401, r.text)
        self.assertIn("Invalid signature", r.text)
