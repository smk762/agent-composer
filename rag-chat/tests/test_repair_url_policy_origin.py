"""url_policy origin matching and the audit_client pinning contract."""

import unittest

import httpx

from app.repair import url_policy


class OriginTests(unittest.TestCase):
    def test_parse_allowlist_rejects_query_fragment_and_empty_port(self) -> None:
        self.assertEqual(url_policy.parse_allowlist("api.example.com?x"), frozenset())
        self.assertEqual(url_policy.parse_allowlist("api.example.com#frag"), frozenset())
        self.assertEqual(url_policy.parse_allowlist("api.example.com:"), frozenset())
        self.assertEqual(url_policy.parse_allowlist("api.example.com:80"), frozenset([("api.example.com", 80)]))

    def test_port_zero_is_not_the_default_port(self) -> None:
        self.assertIsNone(url_policy._origin("http://audit.example:0/"))
        self.assertIsNone(url_policy._origin("https://audit.example:0"))
        self.assertEqual(url_policy._origin("http://audit.example/"), ("audit.example", 80))

    def test_port_zero_does_not_match_a_configured_origin(self) -> None:
        problem = url_policy.check_audit_url(
            "http://audit.example:0/", "audit_api_url", allowlist="", configured=("http://audit.example",),
        )
        self.assertIsNotNone(problem)

    def test_configured_origin_matches_on_scheme_too(self) -> None:
        configured = ("https://audit.example",)
        check = lambda u: url_policy.check_audit_url(u, "audit_api_url", allowlist="", configured=configured)  # noqa: E731
        self.assertIsNone(check("https://audit.example/"))
        self.assertIsNone(check("https://audit.example:443"))
        # Same host and port, plain http: the token would travel in cleartext.
        self.assertIn("not allowed", check("http://audit.example:443/") or "")


class AuditClientTests(unittest.TestCase):
    def test_pinning_cannot_be_overridden(self) -> None:
        for kwargs in (
            {"transport": httpx.MockTransport(lambda r: httpx.Response(200))},
            {"transport": httpx.AsyncHTTPTransport()},
            {"trust_env": True},
            {"trust_env": False},
            {"proxy": "http://proxy.example:3128"},
            {"mounts": {"all://": httpx.AsyncHTTPTransport()}},
        ):
            with self.assertRaises(TypeError, msg=kwargs):
                url_policy.audit_client(**kwargs)

    def test_default_and_wrapped_transports_are_pinned(self) -> None:
        client = url_policy.audit_client(timeout=5)
        self.assertIsInstance(client._transport, url_policy.PinnedTransport)
        self.assertFalse(client.trust_env)
        wrapped = url_policy.PinnedTransport(httpx.MockTransport(lambda r: httpx.Response(200)))
        self.assertIs(url_policy.audit_client(transport=wrapped)._transport, wrapped)


if __name__ == "__main__":
    unittest.main()
