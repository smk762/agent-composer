"""AUDIT_API_TOKEN and the audit base URLs drop env-file whitespace and trailing slashes.

A trailing newline on the token makes the bearer header mismatch, and a trailing
slash on either base URL produces ``//`` paths. Other secrets and URLs in config
already strip; these three must too.
"""

import importlib
import os
import unittest
from unittest.mock import patch

_KEYS = ("AI_AUDIT_API_TOKEN", "AUDIT_API_URL", "AI_AUDIT_PUBLIC_BASE_URL")


class AuditConfigStripTests(unittest.TestCase):
    def _reload(self, overrides: dict) -> None:
        from app import config

        env = {k: v for k, v in os.environ.items() if k not in _KEYS}
        env.update(overrides)
        with patch.dict(os.environ, env, clear=True):
            importlib.reload(config)
        self.addCleanup(lambda: importlib.reload(config))
        return config

    def test_token_and_base_urls_strip_whitespace_and_trailing_slash(self) -> None:
        config = self._reload({
            "AI_AUDIT_API_TOKEN": "  secret-token\n",
            "AUDIT_API_URL": "http://audit.example:8765/\n",
            "AI_AUDIT_PUBLIC_BASE_URL": " http://packs.example:8765/ ",
        })
        self.assertEqual(config.AUDIT_API_TOKEN, "secret-token")
        self.assertEqual(config.AUDIT_API_URL, "http://audit.example:8765")
        self.assertEqual(config.AUDIT_PACK_BASE_URL, "http://packs.example:8765")

    def test_pack_base_falls_back_to_stripped_audit_api_url(self) -> None:
        config = self._reload({
            "AI_AUDIT_API_TOKEN": "token",
            "AUDIT_API_URL": " http://audit.example:8765/ ",
        })
        self.assertEqual(config.AUDIT_API_URL, "http://audit.example:8765")
        self.assertEqual(config.AUDIT_PACK_BASE_URL, "http://audit.example:8765")


if __name__ == "__main__":
    unittest.main()
