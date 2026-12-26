"""read_unencrypted decodes a plain:-prefixed stored provider key."""
import base64
import unittest

from app.providers._crypto import read_unencrypted


class PlainPrefixDecodeTests(unittest.TestCase):
    def test_read_unencrypted_accepts_a_plain_prefix(self) -> None:
        # pack-agent-composer-71c877d63e: ':' in the prefix used to fail the alphabet check.
        stored = "plain:" + base64.urlsafe_b64encode(b"sk-dev").decode()
        self.assertEqual(read_unencrypted(stored), "sk-dev")


if __name__ == "__main__":
    unittest.main()
