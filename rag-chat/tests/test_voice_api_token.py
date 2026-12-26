"""rag-chat sends ECHO_API_TOKEN on the voice calls argus-echo closes to callers without one.

No network: httpx is mocked (test_voice_lease's harness). The engine stand-in answers as echo's does off loopback:
401 without a token it knows.
"""

import asyncio
import json
import os
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from app.routers import voice
from tests.test_voice_lease import MISO, XTTS, _Base as _LeaseBase

API = "a" * 32
CLONE = "c" * 32
WHISPER = "http://whisper-host:8144"
SYNTH = ("/api/voice/synthesise", "/api/voice/synthesise/stream", "/api/voice/synthesise/pcm")
CLIP = {"audio": ("a.wav", b"RIFF", "audio/wav")}


class _Base(_LeaseBase):
    api, clone, allowed = API, CLONE, "miso-host,whisper-host,xtts"

    def setUp(self) -> None:
        super().setUp()
        for p in (
            patch.object(voice, "ECHO_API_TOKEN", self.api),
            patch.object(voice, "ECHO_CLONE_TOKEN", self.clone),
            patch.object(voice, "WHISPER_URL", WHISPER),
            patch.object(voice, "tts_engine_url", lambda engine=None: MISO),
            patch.dict(os.environ, {"ARGUS_PLAIN_HTTP_KEY_HOSTS": self.allowed}),
        ):
            p.start()
            self.addCleanup(p.stop)
        self._chain([("miso", MISO)])
        self._route(self._echo)

    @staticmethod
    def _echo(req: httpx.Request) -> httpx.Response:
        if req.headers.get("authorization") not in (f"Bearer {API}", f"Bearer {CLONE}"):
            return httpx.Response(401, json={"detail": "bearer token required"})
        if req.url.path.endswith("/stream"):
            return httpx.Response(200, content=b"\0" * 8)
        return httpx.Response(200, json={"audio_url": "", "duration": 1.0, "text": "hi", "clips": []})

    def _say(self, route: str, **fields) -> httpx.Response:
        return self.client.post(route, json={"text": "Hello.", "pause_ms": 0, **fields})

    def _sent(self) -> set:
        return {r.headers.get("authorization") for r in self.requests}


class SentTests(_Base):
    def test_every_synth_route_carries_the_api_token_without_a_clone(self) -> None:
        for route in SYNTH:
            with self.subTest(route):
                r = self._say(route, speaker="vivian")
                self.assertEqual(r.status_code, 200, r.text)
                self.assertNotIn("error", r.text)
        self.assertEqual(self._sent(), {f"Bearer {API}"})

    def test_paced_synthesis_carries_it_and_never_to_the_audio_host(self) -> None:
        def handler(req):
            if req.method == "GET":
                return httpx.Response(200, content=b"not a wav")  # stitching fails; single-shot follows
            r = self._echo(req)
            return r if r.status_code != 200 else httpx.Response(200, json={"audio_url": "https://cdn.example/a.wav"})

        self._route(handler)

        async def same(url, engine_url):
            return url

        with patch.object(voice, "VOICE_S3_REHOST", True), patch.object(voice, "_rehost_audio_url", same), \
                patch.object(voice, "VOICE_AUDIO_ALLOWED_HOSTS", "cdn.example"):
            r = self._say(SYNTH[0], text="One. Two.", pause_ms=100)
        self.assertEqual(r.status_code, 200, r.text)
        by_method = {(q.method, q.headers.get("authorization")) for q in self.requests}
        self.assertEqual(by_method, {("POST", f"Bearer {API}"), ("GET", None)})

    def test_xtts_carries_it_under_a_gpu_lease(self) -> None:
        self._leases()
        self._chain([("xtts", XTTS)])
        self.assertEqual(self._say(SYNTH[0]).status_code, 200)
        self.assertEqual(self._sent(), {f"Bearer {API}"})

    def test_transcription_and_clip_analysis_carry_it(self) -> None:
        for route in ("/api/voice/transcribe", "/api/voice/analyze"):
            with self.subTest(route):
                r = self.client.post(route, files=CLIP)
                self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual({q.url.host for q in self.requests}, {"whisper-host", "miso-host"})
        self.assertEqual(self._sent(), {f"Bearer {API}"})

    def test_a_clones_speech_carries_the_clone_token_instead(self) -> None:
        self.assertEqual(self._say(SYNTH[0], voice_clone_id="alice").status_code, 200)
        self.assertEqual(self._sent(), {f"Bearer {CLONE}"})


class NoCloneTokenTests(_Base):
    clone = ""

    def test_a_clones_speech_falls_back_to_the_api_token(self) -> None:
        self.assertEqual(self._say(SYNTH[0], voice_clone_id="alice").status_code, 200)
        self.assertEqual(self._sent(), {f"Bearer {API}"})


class RefusedTests(_Base):
    api = clone = ""

    def test_an_engines_401_is_a_502_not_the_callers_key(self) -> None:
        for route in (SYNTH[0], SYNTH[2]):
            with self.subTest(route), self.assertLogs("rag-chat", level="ERROR"):
                r = self._say(route)
                self.assertEqual(r.status_code, 502, r.text)
                self.assertIn("refused rag-chat's token", r.json()["detail"])
        for route in ("/api/voice/transcribe", "/api/voice/analyze"):
            with self.subTest(route), self.assertLogs("rag-chat", level="ERROR"):
                self.assertEqual(self.client.post(route, files=CLIP).status_code, 502)

    def test_the_sse_route_reports_it_as_a_502_too(self) -> None:
        event = json.loads(self._say(SYNTH[1]).text.split("data: ", 1)[1].split("\n")[0])
        self.assertEqual(event["status"], 502)


class PlainHttpTests(_Base):
    allowed = ""

    def test_an_unlisted_plain_http_host_never_gets_it(self) -> None:
        with self.assertLogs("rag-chat", level="WARNING") as logged:
            self._say(SYNTH[0])
            self.client.post("/api/voice/transcribe", files=CLIP)
        self.assertEqual(self._sent(), {None})
        self.assertIn("whisper-host:8144", "\n".join(logged.output))
        self.assertNotIn(API, "\n".join(logged.output))


class StartupWarningTests(unittest.TestCase):
    """pack-agent-composer-e9cb75c5eb: an engine the tokens can't go to is named when rag-chat starts."""

    def _start(self, token: str, allowed: str, whisper: str = WHISPER) -> str:
        from app import main, retrieval

        async def start_and_stop() -> None:
            async with main.lifespan(main.app):
                pass

        with patch.object(voice, "ECHO_API_TOKEN", token), patch.object(voice, "ECHO_CLONE_TOKEN", ""), \
                patch.object(voice, "WHISPER_URL", whisper), \
                patch.object(voice, "TTS_ENGINES", {"xtts": "https://xtts-host", "miso": "http://127.0.0.1:8034"}), \
                patch.object(retrieval, "embedder_status", AsyncMock(return_value={})), \
                patch.dict(os.environ, {"ARGUS_PLAIN_HTTP_KEY_HOSTS": allowed}), \
                self.assertLogs("rag-chat", level="WARNING") as logged:
            voice.log.warning("assertLogs needs a line")
            asyncio.run(start_and_stop())
        return "\n".join(line for line in logged.output if "ARGUS_PLAIN_HTTP_KEY_HOSTS" in line)

    def test_only_an_unlisted_plain_http_engine_is_named(self) -> None:
        out = self._start(API, "")
        self.assertIn("whisper-host:8144", out)
        self.assertIn("cleartext", out)
        for quiet in ("xtts-host", "127.0.0.1", API):
            self.assertNotIn(quiet, out)

    def test_a_malformed_engine_url_does_not_stop_startup(self) -> None:
        self.assertEqual(self._start(API, "", "http://[::1:8144"), "")

    def test_silent_when_the_host_is_listed_or_no_token_is_set(self) -> None:
        self.assertEqual(self._start(API, "whisper-host"), "")
        self.assertEqual(self._start("", ""), "")
