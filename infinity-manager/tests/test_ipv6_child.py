"""INFINITY_CHILD_HOST may be an IPv6 loopback literal (pack-agent-composer-a283cd3c8c).

UPSTREAM is built at import, so each case imports manager afresh in a child interpreter.
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path

SERVICE = Path(__file__).resolve().parents[1]


class Ipv6ChildTests(unittest.TestCase):
    def _embeddings_url(self, host: str) -> str:
        code = (
            "import manager; url = manager._upstream_url('embeddings'); "
            "print(url, url.host, url.port, sorted(manager._upstream_origin()[1]))"
        )
        done = subprocess.run(
            [sys.executable, "-c", code], cwd=SERVICE, capture_output=True, text=True, timeout=60,
            env={**os.environ, "INFINITY_CHILD_HOST": host, "INFINITY_CHILD_PORT": "7998"},
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.strip()

    def test_an_ipv6_child_gets_a_bracketed_url(self) -> None:
        for host in ("::1", "[::1]"):
            with self.subTest(host=host):
                self.assertEqual(
                    self._embeddings_url(host),
                    "http://[::1]:7998/embeddings ::1 7998 ['127.0.0.1', '::1', 'localhost']",
                )

    def test_other_hosts_are_unchanged(self) -> None:
        self.assertTrue(self._embeddings_url("127.0.0.1").startswith("http://127.0.0.1:7998/embeddings "))


if __name__ == "__main__":
    unittest.main()
