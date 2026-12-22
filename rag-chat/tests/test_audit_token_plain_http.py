"""AI_AUDIT_API_TOKEN is not sent over plain HTTP to a host nobody listed."""

import unittest
from unittest.mock import patch

from app.repair.url_policy import audit_auth_headers


class AuditTokenPlainHttpTests(unittest.TestCase):
    def test_plain_http_unlisted_host_gets_no_token(self) -> None:
        with patch.dict("os.environ", {"ARGUS_PLAIN_HTTP_KEY_HOSTS": ""}):
            self.assertEqual(audit_auth_headers("http://host.docker.internal:8765", "secret"), {})
            self.assertEqual(audit_auth_headers("http://audit.lan:8765", "secret"), {})

    def test_https_loopback_and_listed_hosts_get_the_token(self) -> None:
        with patch.dict("os.environ", {"ARGUS_PLAIN_HTTP_KEY_HOSTS": "host.docker.internal"}):
            self.assertEqual(
                audit_auth_headers("https://audit.example:8765", "secret"),
                {"X-API-Token": "secret"},
            )
            self.assertEqual(
                audit_auth_headers("http://127.0.0.1:8765", "secret"),
                {"X-API-Token": "secret"},
            )
            self.assertEqual(
                audit_auth_headers("http://host.docker.internal:8765", "secret"),
                {"X-API-Token": "secret"},
            )
