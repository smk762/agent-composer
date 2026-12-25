"""rag-ingest signing/encryption: HKDF envelope key, envelope age limit and error mapping,
whitespace secrets, redis URL redaction. No network."""

import asyncio
import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

os.environ.setdefault("INGEST_NONCE_DB", os.path.join(tempfile.mkdtemp(prefix="ingest-test-"), "nonces.db"))

SECRET = "test-only-secret-0123456789abcdef"
with mock.patch.dict("os.environ", {"INGEST_SHARED_SECRET": SECRET}):
    from app import main  # main refuses to import without a secret

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from fastapi import HTTPException

PAYLOAD = {"docs": [{"id": "d1", "text": "hello"}]}


class _Req:
    def __init__(self, body: bytes) -> None:
        self._body = body

    async def body(self) -> bytes:
        return self._body


def _open(body: dict, require_encryption: bool = False):
    with mock.patch.object(main, "verify_signature", lambda *a, **k: None), \
            mock.patch.object(main, "REQUIRE_ENCRYPTION", require_encryption):
        return asyncio.run(main._signed_json(_Req(json.dumps(body).encode()), "1", "n", "s"))


def _hkdf_key(secret: str) -> bytes:
    hkdf = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"rag-ingest/envelope-fernet/v1")
    return base64.urlsafe_b64encode(hkdf.derive(secret.encode()))


def _legacy_key(secret: str) -> bytes:
    """The old envelope key: the HMAC signing key's bytes, reused."""
    return base64.urlsafe_b64encode(hashlib.sha256(secret.encode()).digest())


class EnvelopeKeyTests(unittest.TestCase):
    def test_envelope_key_is_hkdf_derived_not_the_signing_key(self) -> None:
        token = Fernet(_hkdf_key(SECRET)).encrypt(json.dumps(PAYLOAD).encode()).decode()
        for enc in (False, True):
            with self.subTest(require_encryption=enc):
                self.assertEqual(_open({"token": token}, enc), PAYLOAD)

    def test_envelope_under_the_signing_key_is_refused(self) -> None:
        token = Fernet(_legacy_key(SECRET)).encrypt(json.dumps(PAYLOAD).encode()).decode()
        with self.assertRaises(HTTPException) as cm:
            _open({"token": token}, True)
        self.assertEqual(cm.exception.status_code, 400)


class EnvelopeHandlingTests(unittest.TestCase):
    def test_envelope_older_than_the_skew_window_is_refused(self) -> None:
        old = int(time.time()) - main.MAX_SKEW_S - 60
        token = main._fernet().encrypt_at_time(json.dumps(PAYLOAD).encode(), old).decode()
        with self.assertRaises(HTTPException) as cm:
            _open({"token": token}, True)
        self.assertEqual(cm.exception.status_code, 400)

    def test_non_string_token_is_400(self) -> None:
        with self.assertRaises(HTTPException) as cm:
            _open({"token": 5}, True)
        self.assertEqual(cm.exception.status_code, 400)

    def test_server_misconfiguration_is_not_reported_as_a_bad_envelope(self) -> None:
        def broken():
            raise RuntimeError("no key")

        token = Fernet(_hkdf_key(SECRET)).encrypt(b"{}").decode()
        with mock.patch.object(main, "_fernet", broken):
            with self.assertRaises(RuntimeError):
                _open({"token": token}, True)

    def test_a_malformed_key_is_a_server_error_not_a_bad_envelope(self) -> None:
        token = Fernet(_hkdf_key(SECRET)).encrypt(b"{}").decode()
        with mock.patch.object(main, "_fernet", lambda: Fernet(b"not-a-fernet-key")):
            with self.assertRaises(ValueError):
                _open({"token": token}, True)

    def test_undecodable_token_is_still_400(self) -> None:
        for token in ("not-a-token", "\ud800"):
            with self.subTest(token=token), self.assertRaises(HTTPException) as cm:
                _open({"token": token}, True)
            self.assertEqual(cm.exception.status_code, 400)


class WhitespaceSecretTests(unittest.TestCase):
    def test_whitespace_padded_short_secret_refuses_to_start(self) -> None:
        for secret in (" " * 32, "\n\t" * 10, "  short  " + " " * 16):
            with self.subTest(secret=repr(secret)):
                r = subprocess.run(
                    [sys.executable, "-c", "import app.main"],
                    cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    env={**os.environ, "INGEST_SHARED_SECRET": secret},
                    capture_output=True, text=True, timeout=120,
                )
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("INGEST_SHARED_SECRET", r.stderr)

    def test_low_entropy_secret_refuses_to_start(self) -> None:
        # pack-agent-composer-d685fb29d1: repeated characters or low-diversity strings must be rejected.
        for secret in (
            "a" * 32,
            "ab" * 20,
            "abcd" * 16,
            "passwordpasswordpasswordpassword",
            "a" * 24 + "bcdefghij",
        ):
            with self.subTest(secret=repr(secret)):
                r = subprocess.run(
                    [sys.executable, "-c", "import app.main"],
                    cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    env={**os.environ, "INGEST_SHARED_SECRET": secret},
                    capture_output=True, text=True, timeout=120,
                )
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("INGEST_SHARED_SECRET", r.stderr)


class RedactedQueryTests(unittest.TestCase):
    def test_password_in_query_is_not_logged(self) -> None:
        for url in ("redis://host:6379/0?password=hunter2", "redis://u@host/0?username=u&password=hunter2"):
            with self.subTest(url=url):
                self.assertNotIn("hunter2", main._redacted(url))


if __name__ == "__main__":
    unittest.main()
