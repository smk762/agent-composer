"""Speaking in a stored clone's voice carries rag-chat's ECHO_CLONE_TOKEN to the engine, which needs its owner's.

No network: httpx is mocked (test_voice_lease's harness). The engine stand-in answers as echo's does: 422 for an
owned clone without the owner's token.
"""

import json
import os
from unittest.mock import patch

import httpx

from app.routers import voice
from tests.test_voice_lease import MISO, REFUSED, XTTS, _Base as _LeaseBase

TOKEN = "c" * 32
BEARER = f"Bearer {TOKEN}"
CLONE = "voice_clones/alice/prompt.pt"
ROUTES = ("/api/voice/synthesise", "/api/voice/synthesise/stream", "/api/voice/synthesise/pcm")


class _Base(_LeaseBase):
    allowed = "miso-host"
    token = TOKEN

    def setUp(self) -> None:
        super().setUp()
        for p in (
            patch.object(voice, "ECHO_CLONE_TOKEN", self.token),
            patch.dict(os.environ, {"ARGUS_PLAIN_HTTP_KEY_HOSTS": self.allowed}),
        ):
            p.start()
            self.addCleanup(p.stop)
        self._chain([("miso", MISO)])
        self._route(self._miso)

    @staticmethod
    def _miso(req: httpx.Request) -> httpx.Response:
        owned = json.loads(req.content).get("voice_clone_id") == CLONE
        if owned and req.headers.get("authorization") != BEARER:
            return httpx.Response(422, json={"detail": "Voice clone not found"})
        if req.url.path.endswith("/stream"):
            return httpx.Response(200, content=b"\0" * 8)
        return httpx.Response(200, json={"audio_url": "", "duration": 1.0})

    def _say(self, route: str, **fields) -> httpx.Response:
        return self.client.post(route, json={"text": "One. Two.", "pause_ms": 0, **fields})

    def _sent(self) -> list:
        return [r.headers.get("authorization") for r in self.requests]


class MisoTests(_Base):
    def test_every_synth_route_speaks_in_an_owned_clone(self) -> None:
        for route in ROUTES:
            with self.subTest(route):
                self.requests.clear()
                r = self._say(route, voice_clone_id=CLONE)
                self.assertEqual(r.status_code, 200, r.text)
                self.assertNotIn("error", r.text)
                # The SSE route calls the engine once per sentence: each call carries it.
                self.assertEqual(self._sent(), [BEARER] * (2 if route.endswith("/stream") else 1))

    def test_paced_synthesis_carries_it_on_every_sentence_and_not_to_the_audio_host(self) -> None:
        def handler(req):
            if req.method == "GET":
                return httpx.Response(200, content=b"not a wav")  # stitching fails; single-shot follows
            r = self._miso(req)
            return r if r.status_code != 200 else httpx.Response(200, json={"audio_url": "https://cdn.example/a.wav"})

        self._route(handler)

        async def same(url, engine_url):
            return url

        with patch.object(voice, "VOICE_S3_REHOST", True), patch.object(voice, "_rehost_audio_url", same), \
                patch.object(voice, "VOICE_AUDIO_ALLOWED_HOSTS", "cdn.example"):
            r = self._say(ROUTES[0], voice_clone_id=CLONE, pause_ms=100)
        self.assertEqual(r.status_code, 200, r.text)
        sent = [(q.method, q.headers.get("authorization")) for q in self.requests]
        self.assertEqual(sent, [("POST", BEARER), ("GET", None)] * 2 + [("POST", BEARER)])

    def test_no_clone_no_token(self) -> None:
        for route in ROUTES:
            self.assertEqual(self._say(route).status_code, 200, route)
        self.assertEqual(set(self._sent()), {None})


class XttsTests(_Base):
    allowed = "xtts,miso-host"

    def test_every_synth_route_speaks_in_an_owned_clone(self) -> None:
        self._leases()
        self._chain([("xtts", XTTS)])
        for route in ROUTES:
            with self.subTest(route):
                r = self._say(route, voice_clone_id=CLONE)
                self.assertEqual(r.status_code, 200, r.text)
                self.assertNotIn("error", r.text)
        self.assertEqual(set(self._sent()), {BEARER})

    def test_no_clone_no_token(self) -> None:
        self._leases()
        self._chain([("xtts", XTTS)])
        for route in ROUTES:
            self.assertEqual(self._say(route).status_code, 200, route)
        self.assertEqual(set(self._sent()), {None})

    def test_falling_back_to_miso_carries_it(self) -> None:
        self._leases(error=REFUSED)
        self._chain([("xtts", XTTS), ("miso", MISO)])
        self.assertEqual(self._say(ROUTES[0], voice_clone_id=CLONE).status_code, 200)
        self.assertEqual(self._sent(), [BEARER])


class PlainHttpTests(_Base):
    allowed = ""

    def test_an_unlisted_plain_http_host_gets_the_request_without_the_token(self) -> None:
        with self.assertLogs("rag-chat", level="WARNING") as logged:
            unowned = self._say(ROUTES[0], voice_clone_id="voice_clones/open/prompt.pt")
            owned = self._say(ROUTES[0], voice_clone_id=CLONE)
        # The engine's 422 "not found" would send the user looking for a clone that is there: say why instead.
        self.assertEqual((unowned.status_code, owned.status_code), (200, 503))
        self.assertIn("ARGUS_PLAIN_HTTP_KEY_HOSTS", owned.json()["detail"])
        self.assertNotIn("miso-host", owned.text)
        self.assertEqual(self._sent(), [None, None])
        self.assertIn("miso-host:8034", "\n".join(logged.output))
        self.assertNotIn(TOKEN, "\n".join(logged.output))

    def test_every_synth_route_says_the_token_was_withheld(self) -> None:
        with patch.object(voice, "VOICE_S3_REHOST", True):
            paced = self._say(ROUTES[0], voice_clone_id=CLONE, pause_ms=100)
        self.assertEqual(paced.status_code, 503, paced.text)
        self.assertEqual(self._say(ROUTES[2], voice_clone_id=CLONE).status_code, 503)
        event = json.loads(self._say(ROUTES[1], voice_clone_id=CLONE).text.split("\n")[0].removeprefix("data: "))
        self.assertEqual(event["status"], 503)
        self.assertIn("ARGUS_PLAIN_HTTP_KEY_HOSTS", event["error"])

    def test_another_refusal_keeps_its_422(self) -> None:
        self._route(lambda req: httpx.Response(422, json={"detail": "text is required"}))
        self.assertEqual(self._say(ROUTES[0], voice_clone_id=CLONE).status_code, 422)
        self.assertEqual(self._say(ROUTES[2], voice_clone_id=CLONE).status_code, 422)


class MissingCloneTests(_Base):
    def test_a_missing_clone_is_a_422_when_the_token_was_sent(self) -> None:
        self._route(lambda req: httpx.Response(422, json={"error": "Voice clone not found: x"}))
        self.assertEqual(self._say(ROUTES[0], voice_clone_id="x").status_code, 422)
        self.assertEqual(self._sent(), [BEARER])


class NoTokenTests(_Base):
    token = ""

    def test_unset_sends_nothing(self) -> None:
        self._say(ROUTES[0], voice_clone_id=CLONE)
        self.assertEqual(self._sent(), [None])
