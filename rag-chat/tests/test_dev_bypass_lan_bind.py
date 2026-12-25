"""DEV_AUTH_BYPASS must not start when rag-chat is published off loopback."""

import os
import unittest
from unittest.mock import patch

from app.config import refuse_dev_bypass_on_lan_bind


class DevBypassLanBindTests(unittest.TestCase):
    def test_loopback_keeps_the_bypass(self) -> None:
        refuse_dev_bypass_on_lan_bind(bypass=True, bind="127.0.0.1")
        refuse_dev_bypass_on_lan_bind(bypass=True, bind="localhost")
        refuse_dev_bypass_on_lan_bind(bypass=False, bind="0.0.0.0")

    def test_a_lan_bind_refuses_the_bypass(self) -> None:
        with self.assertRaises(RuntimeError) as cm:
            refuse_dev_bypass_on_lan_bind(bypass=True, bind="0.0.0.0")
        self.assertIn("DEV_AUTH_BYPASS", str(cm.exception))
        with self.assertRaises(RuntimeError):
            refuse_dev_bypass_on_lan_bind(bypass=True, bind="192.168.1.10")

    def test_a_configured_tunnel_refuses_the_bypass_on_loopback_too(self) -> None:
        # pack-agent-composer-d2777a2cd1: cloudflared reaches rag-chat past its loopback bind.
        with patch.dict(os.environ, {"RAG_CHAT_TUNNEL_CONFIGURED": "1"}):
            with self.assertRaises(RuntimeError) as cm:
                refuse_dev_bypass_on_lan_bind(bypass=True, bind="127.0.0.1")
            self.assertIn("CF_TUNNEL_TOKEN", str(cm.exception))
            refuse_dev_bypass_on_lan_bind(bypass=False, bind="127.0.0.1")
        with patch.dict(os.environ, {"RAG_CHAT_TUNNEL_CONFIGURED": ""}):  # what compose sends without a token
            refuse_dev_bypass_on_lan_bind(bypass=True, bind="127.0.0.1")

    def test_empty_and_non_ip_127_binds_refuse_bypass(self) -> None:
        for ok in ("::1", "[::1]", "127.0.0.2", "localhost"):
            with self.subTest(ok=ok):
                refuse_dev_bypass_on_lan_bind(bypass=True, bind=ok)
        for bad in ("", "   ", "127.evil.com", "127.999.0.1"):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                refuse_dev_bypass_on_lan_bind(bypass=True, bind=bad)
