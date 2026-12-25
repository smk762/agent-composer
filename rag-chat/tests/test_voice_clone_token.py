"""rag-chat sends its ECHO_CLONE_TOKEN to an engine's clone routes and to Miso with a clone's voice, nothing else.

argus-echo closes /clone-voice, /clones/import, /clones/{id}/download and DELETE /clones/{id} to anything but a
named consumer's token. No network: httpx.AsyncClient is replaced by a recorder that keeps each call's headers.
"""

import os
import unittest
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import auth
from app.db import get_db
from app.routers import voice
from tests.clone_db import CloneDb

TOKEN = "c" * 32
BEARER = {"Authorization": f"Bearer {TOKEN}"}
CLIP = {"audio": ("a.wav", b"RIFF0000", "audio/wav")}
ARCHIVE = {"archive": ("v.zip", b"PK", "application/zip")}


def _recorder(status: int = 200):
    calls: list[tuple[str, str, dict]] = []

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def _call(self, method, url, headers=None, **kw):
            calls.append((method, url, dict(headers or {})))
            # Only a GET of /clones lists: a POST there creates, and gets the create body and the
            # status the test asked for (6fcc54732f).
            listing = method == "GET" and url.endswith("/clones")
            body = {"clones": []} if listing else {"voice_clone_id": "x"}
            # Nothing is stored until something was posted, so asking for a new clone's id finds none.
            missing = status == 200 and url.endswith("/download") and not any(m == "POST" for m, _, _ in calls)
            return httpx.Response(404 if missing else status, json=body, request=httpx.Request(method, url))

        async def get(self, url, **kw):
            return await self._call("GET", url, **kw)

        async def post(self, url, **kw):
            return await self._call("POST", url, **kw)

        async def delete(self, url, **kw):
            return await self._call("DELETE", url, **kw)

        def stream(self, method, url, **kw):
            outer = self

            class _Ctx:
                async def __aenter__(self):
                    return await outer._call(method, url, **kw)

                async def __aexit__(self, *exc):
                    return False

            return _Ctx()

    return _Client, calls


class RecorderTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_post_to_the_collection_is_not_a_listing(self) -> None:
        client_cls, _ = _recorder(201)
        async with client_cls() as c:
            created = await c.post("https://tts.example/clones")
            listed = await c.get("https://tts.example/clones")
        self.assertEqual((created.status_code, created.json()), (201, {"voice_clone_id": "x"}))
        self.assertEqual((listed.status_code, listed.json()), (201, {"clones": []}))


class _Base(unittest.TestCase):
    base = "https://tts.example"
    token = TOKEN
    allowed = ""

    def setUp(self) -> None:
        app = FastAPI()
        app.include_router(voice.router)
        app.dependency_overrides[get_db] = CloneDb(self).get_db
        self.client = TestClient(app)
        for p in (
            patch.object(auth, "DEV_AUTH_BYPASS", True),
            patch.object(voice, "TTS_ENGINES", {"tts": self.base}),
            patch.object(voice, "_tts_base", lambda engine: self.base),
            patch.object(voice, "ECHO_CLONE_TOKEN", self.token),
            patch.dict(os.environ, {"ARGUS_PLAIN_HTTP_KEY_HOSTS": self.allowed}),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _with(self, status: int = 200):
        client_cls, calls = _recorder(status)
        p = patch.object(voice.httpx, "AsyncClient", client_cls)
        p.start()
        self.addCleanup(p.stop)
        return calls

    def _clone_calls(self):
        """Each guarded route once: (response, the engine route it must reach)."""
        return [
            (self.client.post("/api/voice/clone", files=CLIP, data={"voice_name": "Alice"}), "/clone-voice"),
            (self.client.post("/api/voice/clones/import", files=ARCHIVE), "/clones/import"),
            (self.client.get("/api/voice/clones/alice/download"), "/clones/alice/download"),
            (self.client.delete("/api/voice/clones/alice"), "/clones/alice"),
        ]


class TokenIsSentTests(_Base):
    def test_every_clone_route_carries_the_token(self) -> None:
        calls = self._with()
        for response, _ in self._clone_calls():
            self.assertEqual(response.status_code, 200, response.text)
        sent = {url.removeprefix(self.base): headers for _, url, headers in calls if not url.endswith("/clones")}
        self.assertEqual(
            sent,
            {route: BEARER for route in ("/clone-voice", "/clones/import", "/clones/alice/download", "/clones/alice")},
        )

    def test_open_engine_routes_get_no_token(self) -> None:
        calls = self._with()
        self.client.post("/api/voice/clone", files=CLIP, data={"voice_name": "Alice"})  # lists /clones first
        self.assertEqual(self.client.get("/api/voice/clones").status_code, 200)
        self.assertEqual(self.client.get("/api/voice/speakers").status_code, 200)
        self.client.post("/api/voice/analyze", files=CLIP)
        others = [(url, headers) for _, url, headers in calls if not url.endswith(("/clone-voice", "/download"))]
        self.assertTrue(others)
        for url, headers in others:
            self.assertEqual(headers, {}, url)

    def test_the_engines_401_is_a_502_about_rag_chats_token(self) -> None:
        # Relayed as a 401, the UI would ask a signed-in user to sign in again.
        self._with(status=401)
        for response, route in self._clone_calls():
            self.assertEqual(response.status_code, 502, route)
            self.assertNotIn(TOKEN, response.text)

    def test_other_engine_errors_keep_their_status(self) -> None:
        self._with(status=503)  # echo's answer while no consumer token is configured there
        for response, route in self._clone_calls():
            self.assertEqual(response.status_code, 503, route)


class NoTokenTests(_Base):
    token = ""
    base = "http://tts:8031"

    def test_unset_sends_no_header_anywhere(self) -> None:
        calls = self._with()
        for response, _ in self._clone_calls():
            self.assertEqual(response.status_code, 200, response.text)
        for _, url, headers in calls:
            self.assertEqual(headers, {}, url)


class PlainHttpTests(_Base):
    base = "http://morpheus:8141"

    def test_the_token_never_goes_to_a_plain_http_host_nobody_allowed(self) -> None:
        calls = self._with()
        with self.assertLogs("rag-chat", level="ERROR") as logged:
            for response, route in self._clone_calls():
                self.assertEqual(response.status_code, 503, route)
                self.assertNotIn("morpheus", response.text)
        self.assertEqual([c for c in calls if c[2]], [])
        self.assertEqual([url for _, url, _ in calls if not url.endswith("/clones")], [])
        self.assertIn("morpheus:8141", "\n".join(logged.output))
        self.assertNotIn(TOKEN, "\n".join(logged.output))

    def test_which_hosts_count_as_plain_http(self) -> None:
        cases = {
            "https://tts.example": None,
            "http://localhost:8141": None,
            "http://127.0.0.1:8141": None,
            "http://[::1]:8141": None,
            "http://[::ffff:127.0.0.1]:8141": None,
            "http://morpheus:8141": "morpheus:8141",
            "http://morpheus": "morpheus:80",
            "http://10.0.0.5:8141": "10.0.0.5:8141",
            "http://localhost.evil.example:8141": "localhost.evil.example:8141",
        }
        for url, refused in cases.items():
            self.assertEqual(voice._plaintext_host(url), refused, url)

    def test_the_allow_list_matches_host_and_optional_port(self) -> None:
        for allowed, refused in (
            ("morpheus", None),
            (" Morpheus:8141 ,other", None),
            ("morpheus:9000", "morpheus:8141"),
            ("morph", "morpheus:8141"),
            ("http://morpheus:8141", None),  # scheme-qualified (cortex 0.20)
            ("https://morpheus:8141", "morpheus:8141"),
            ("", "morpheus:8141"),
        ):
            with patch.dict(os.environ, {"ARGUS_PLAIN_HTTP_KEY_HOSTS": allowed}):
                self.assertEqual(voice._plaintext_host(self.base), refused, allowed)

    def test_bracketed_ipv6_entries_match(self) -> None:
        # pack-agent-composer-17f5f6b585: "[2001:db8::1]" kept its brackets and never matched.
        url = "http://[2001:db8::1]:8141"
        for allowed, refused in (
            ("[2001:db8::1]", None),
            ("[2001:db8::1]:8141", None),
            ("[2001:db8::1]:9000", "[2001:db8::1]:8141"),
            ("[2001:db8::2]", "[2001:db8::1]:8141"),
        ):
            with patch.dict(os.environ, {"ARGUS_PLAIN_HTTP_KEY_HOSTS": allowed}):
                self.assertEqual(voice._plaintext_host(url), refused, allowed)


class AllowedPlainHttpTests(_Base):
    base = "http://morpheus:8141"
    allowed = "morpheus:8141"

    def test_a_listed_host_gets_the_token(self) -> None:
        calls = self._with()
        self.assertEqual(self.client.delete("/api/voice/clones/alice").status_code, 200)
        self.assertEqual(calls, [("DELETE", f"{self.base}/clones/alice", BEARER)])


if __name__ == "__main__":
    unittest.main()
