"""Reading an old base64 provider key, to encrypt it, never hands back an undecodable stored value as the key."""

import os
import unittest
from unittest import mock

from app.providers._crypto import decrypt_value, read_unencrypted


class UndecodableStoredKeyTests(unittest.TestCase):
    def test_undecodable_legacy_value_is_none_not_the_raw_value(self) -> None:
        with mock.patch.dict(os.environ, {"PROVIDER_ENCRYPTION_KEY": ""}):
            self.assertIsNone(read_unencrypted("not*base64!"))

    def test_undecodable_plain_value_is_none(self) -> None:
        with mock.patch.dict(os.environ, {"PROVIDER_ENCRYPTION_KEY": ""}):
            self.assertIsNone(read_unencrypted("plain:abc"))

    def test_value_decoding_to_nothing_is_none(self) -> None:
        with mock.patch.dict(os.environ, {"PROVIDER_ENCRYPTION_KEY": ""}):
            self.assertIsNone(read_unencrypted("plain:%%%"))

    def test_fernet_token_without_a_key_is_none(self) -> None:
        with mock.patch.dict(os.environ, {"PROVIDER_ENCRYPTION_KEY": ""}):
            self.assertIsNone(decrypt_value("gAAAAABexampletoken=="))

    def test_corrupted_value_with_stray_punctuation_is_none(self) -> None:
        with mock.patch.dict(os.environ, {"PROVIDER_ENCRYPTION_KEY": ""}):
            self.assertIsNone(read_unencrypted("plain:c2st!@#$NDU2Nzg5MA=="))
            self.assertIsNone(read_unencrypted("c2st!@#$NDU2Nzg5MA=="))

    def test_value_with_whitespace_is_none(self) -> None:
        with mock.patch.dict(os.environ, {"PROVIDER_ENCRYPTION_KEY": ""}):
            self.assertIsNone(read_unencrypted("plain:c2steXNl Y3JldA=="))
            self.assertIsNone(read_unencrypted("c2steXNl Y3JldA=="))
            self.assertIsNone(read_unencrypted("plain:c2steXNl\nY3JldA=="))
            self.assertIsNone(read_unencrypted("plain:c2steXNlY3JldA== "))

    def test_value_with_standard_base64_chars_is_none(self) -> None:
        with mock.patch.dict(os.environ, {"PROVIDER_ENCRYPTION_KEY": ""}):
            self.assertIsNone(read_unencrypted("plain:4L+A"))
            self.assertIsNone(read_unencrypted("plain:4YC/"))
            self.assertIsNone(read_unencrypted("4L+A"))
            self.assertIsNone(read_unencrypted("4YC/"))

    def test_valid_urlsafe_base64_with_dash_and_underscore(self) -> None:
        with mock.patch.dict(os.environ, {"PROVIDER_ENCRYPTION_KEY": ""}):
            self.assertEqual(read_unencrypted("plain:4L-A"), "\u0fc0")
            self.assertEqual(read_unencrypted("plain:4YC_"), "\u103f")
            self.assertEqual(read_unencrypted("4L-A"), "\u0fc0")
            self.assertEqual(read_unencrypted("4YC_"), "\u103f")


if __name__ == "__main__":
    unittest.main()
