"""Provider API keys at rest fail closed: never silently stored as reversible base64. No network."""

import base64
import builtins
import os
import unittest
from unittest import mock

from app.providers import _crypto
from app.providers._crypto import decrypt_value, encrypt_value


def _env(**values):
    clean = {k: v for k, v in os.environ.items()
             if k not in ("PROVIDER_ENCRYPTION_KEY", "ALLOW_PLAINTEXT_PROVIDER_KEYS")}
    clean.update(values)
    return mock.patch.dict(os.environ, clean, clear=True)


class ProviderKeyStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        # No cached Fernet or key from another test.
        for name, value in (("_FERNET", None), ("_FERNET_FOR", None)):
            if hasattr(_crypto, name):
                p = mock.patch.object(_crypto, name, value)
                p.start()
                self.addCleanup(p.stop)

    def test_no_key_refuses_to_store_plaintext(self) -> None:
        # Old behaviour returned the key in base64 as the "encrypted" token; now no token at all.
        with _env():
            with self.assertRaises(_crypto.ProviderKeyEncryptionError):
                encrypt_value("sk-secret")

    def test_a_whitespace_key_is_no_key(self) -> None:
        # pack-agent-composer-69ba3a4def: " " used to encrypt with a passphrase anyone would guess.
        for blank in (" ", "\t \n"):
            with self.subTest(key=blank), _env(PROVIDER_ENCRYPTION_KEY=blank):
                with self.assertRaises(_crypto.ProviderKeyEncryptionError):
                    encrypt_value("sk-secret")
                with self.assertLogs("rag-chat.crypto", level="ERROR"):
                    _crypto.check_provider_encryption()

    def test_retired_plaintext_opt_in_still_refuses(self) -> None:
        # ALLOW_PLAINTEXT_PROVIDER_KEYS no longer downgrades storage to base64.
        with _env(ALLOW_PLAINTEXT_PROVIDER_KEYS="1"):
            with self.assertRaises(_crypto.ProviderKeyEncryptionError):
                encrypt_value("sk-secret")

    def test_a_base64_key_is_refused_with_or_without_a_passphrase(self) -> None:
        encoded = base64.urlsafe_b64encode(b"sk-old").decode()
        for env in ({}, {"PROVIDER_ENCRYPTION_KEY": "passphrase"}):
            for stored in (encoded, "plain:" + encoded):
                with self.subTest(env=env, stored=stored[:6]), _env(**env), \
                        self.assertLogs("rag-chat.crypto", level="ERROR") as logged:
                    self.assertIsNone(decrypt_value(stored))
                self.assertIn("reencrypt_keys --apply", logged.output[0])
                self.assertNotIn(encoded, logged.output[0])

    def test_key_set_but_cryptography_missing_is_an_error(self) -> None:
        real_import = builtins.__import__

        def no_cryptography(name, *args, **kwargs):
            if name.startswith("cryptography"):
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        with _env(PROVIDER_ENCRYPTION_KEY="passphrase"), mock.patch.object(builtins, "__import__", no_cryptography):
            # Raises rather than returning a token, so nothing (base64 or plain) can be stored.
            with self.assertRaises(_crypto.ProviderKeyEncryptionError) as caught:
                encrypt_value("sk-secret")
        self.assertIn("cryptography", str(caught.exception))

    def test_encrypted_round_trip(self) -> None:
        with _env(PROVIDER_ENCRYPTION_KEY="passphrase"):
            token = encrypt_value("sk-secret")
            self.assertNotIn("sk-secret", token)
            self.assertEqual(decrypt_value(token), "sk-secret")


if __name__ == "__main__":
    unittest.main()
