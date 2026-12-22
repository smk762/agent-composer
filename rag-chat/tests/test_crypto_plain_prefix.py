"""_b64_text decodes a plain:-prefixed stored provider key."""
import base64
import unittest

from app.providers._crypto import _b64_text


class PlainPrefixDecodeTests(unittest.TestCase):
    def test_b64_text_accepts_a_plain_prefix(self) -> None:
        # pack-agent-composer-71c877d63e: ':' in the prefix used to fail the alphabet check.
        stored = "plain:" + base64.urlsafe_b64encode(b"sk-dev").decode()
        self.assertEqual(_b64_text(stored), "sk-dev")


if __name__ == "__main__":
    unittest.main()
