"""Voice proxy: upstream failures map to clean 5xx errors, no internal detail leaks, PCM cleanup, 8-bit silence.

No network: httpx.AsyncClient is swapped for one over an httpx.MockTransport.
"""

import asyncio
import gzip
import io
import json
import unittest
import wave
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import auth
from app.auth import require_user
from app.db import get_db
from app.models.schemas import AuthContext
from app.routers import voice
from tests.clone_db import CloneDb

BASE = "http://tts-internal-host:8031"
ALT = "http://fallback-host:8031"
WHISPER = "http://whisper-internal:8031"
_RealAsyncClient = httpx.AsyncClient


def _wav(width: int = 2, frames: int = 10) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(width)
        w.setframerate(1000)
        w.writeframes((b"\x80" if width == 1 else b"\x01") * width * frames)
    return buf.getvalue()


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        app = FastAPI()
        app.include_router(voice.router)
        app.dependency_overrides[get_db] = CloneDb(self).get_db
        self.client = TestClient(app)
        self.closed: list[str] = []
        for p in (
            patch.object(auth, "DEV_AUTH_BYPASS", True),
            patch.object(voice, "TTS_ENGINES", {"tts": BASE}),
            patch.object(voice, "_tts_base", lambda engine: BASE),
            patch.object(voice, "WHISPER_URL", WHISPER),
            patch.object(voice, "VOICE_S3_REHOST", False),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _route(self, handler):
        closed = self.closed

        class _Client(_RealAsyncClient):
            def __init__(self, *a, **kw):
                kw["transport"] = httpx.MockTransport(handler)
                super().__init__(*a, **kw)

            async def aclose(self):
                closed.append("client")
                await super().aclose()

        p = patch.object(voice.httpx, "AsyncClient", _Client)
        p.start()
        self.addCleanup(p.stop)


def _raise(exc_cls):
    def handler(request):
        raise exc_cls("boom at " + str(request.url), request=request)

    return handler


class TransportErrorTests(_Base):
    """Timeouts are 504, other transport failures 503, bad JSON 502 (not a raw 500)."""

    def _clone(self):
        return self.client.post(
            "/api/voice/clone",
            files=[("audio", ("a.wav", b"x", "audio/wav"))],
            data={"voice_name": "v", "replace": "true"},
        )

    def _transcribe(self):
        return self.client.post("/api/voice/transcribe", files={"audio": ("a.webm", b"x", "audio/webm")})

    def _analyze(self):
        return self.client.post("/api/voice/analyze", files=[("audio", ("a.wav", b"x", "audio/wav"))])

    def test_clone_timeout_and_transport_error(self) -> None:
        self._route(_raise(httpx.ReadTimeout))
        r = self._clone()
        self.assertEqual(r.status_code, 504, r.text)
        self.assertNotIn("tts-internal-host", r.text)

    def test_clone_write_error_is_503(self) -> None:
        self._route(_raise(httpx.WriteError))
        self.assertEqual(self._clone().status_code, 503)

    def test_clone_non_json_is_502(self) -> None:
        self._route(lambda req: httpx.Response(200, text="<html>oops</html>"))
        self.assertEqual(self._clone().status_code, 502)

    def test_transcribe_timeout_transport_and_bad_json(self) -> None:
        self._route(_raise(httpx.ReadTimeout))
        r = self._transcribe()
        self.assertEqual(r.status_code, 504, r.text)
        self.assertNotIn("whisper-internal", r.text)
        self._route(_raise(httpx.RemoteProtocolError))
        self.assertEqual(self._transcribe().status_code, 503)
        self._route(lambda req: httpx.Response(200, text="not json"))
        self.assertEqual(self._transcribe().status_code, 502)

    def test_transcribe_still_ok(self) -> None:
        self._route(lambda req: httpx.Response(200, json={"text": "hi", "language": "en"}))
        r = self._transcribe()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["text"], "hi")

    def test_transcribe_rejects_oversized_upload(self) -> None:
        calls = []
        self._route(lambda req: calls.append(req) or httpx.Response(200, json={}))
        with patch.object(voice, "VOICE_CLIP_MAX_BYTES", 4):
            r = self.client.post("/api/voice/transcribe", files={"audio": ("a.webm", b"x" * 10, "audio/webm")})
        self.assertEqual(r.status_code, 413, r.text)
        self.assertEqual(calls, [])

    def test_analyze_timeout_and_transport_error(self) -> None:
        self._route(_raise(httpx.ReadTimeout))
        self.assertEqual(self._analyze().status_code, 504)
        self._route(_raise(httpx.ReadError))
        self.assertEqual(self._analyze().status_code, 503)

    def test_upstream_http_error_still_relayed(self) -> None:
        self._route(lambda req: httpx.Response(422, text="bad clip"))
        r = self._analyze()
        self.assertEqual(r.status_code, 422)
        self.assertIn("bad clip", r.text)


class DeleteTests(_Base):
    def test_empty_204_is_success(self) -> None:
        self._route(lambda req: httpx.Response(204))
        r = self.client.delete("/api/voice/clones/alice")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json(), {"deleted": "alice"})

    def test_json_body_passed_through(self) -> None:
        self._route(lambda req: httpx.Response(200, json={"deleted": True, "id": "alice"}))
        self.assertEqual(self.client.delete("/api/voice/clones/alice").json(), {"deleted": True, "id": "alice"})


class NoLeakTests(_Base):
    def test_synthesise_503_hides_engine_urls(self) -> None:
        self._route(_raise(httpx.ConnectError))
        with patch.object(voice, "tts_engine_chain", lambda e: [("tts", BASE), ("alt", ALT)]):
            r = self.client.post("/api/voice/synthesise", json={"text": "hi", "pause_ms": 0})
        self.assertEqual(r.status_code, 503)
        self.assertNotIn("host", r.text)

    def test_synthesise_falls_back_on_unreachable_engine(self) -> None:
        def handler(req):
            if req.url.host == "tts-internal-host":
                raise httpx.ConnectError("down", request=req)
            return httpx.Response(200, json={"audio_url": "", "duration": 1})

        self._route(handler)
        with patch.object(voice, "tts_engine_chain", lambda e: [("tts", BASE), ("alt", ALT)]):
            r = self.client.post("/api/voice/synthesise", json={"text": "hi", "pause_ms": 0})
        self.assertEqual(r.status_code, 200, r.text)

    def test_pcm_503_hides_engine_urls(self) -> None:
        self._route(_raise(httpx.ConnectError))
        with patch.object(voice, "tts_engine_chain", lambda e: [("tts", BASE)]):
            r = self.client.post("/api/voice/synthesise/pcm", json={"text": "hi"})
        self.assertEqual(r.status_code, 503)
        self.assertNotIn("host", r.text)
        self.assertIn("client", self.closed)

    def _stream_events(self, handler):
        self._route(handler)
        with patch.object(voice, "tts_engine_chain", lambda e: [("tts", BASE)]):
            r = self.client.post("/api/voice/synthesise/stream", json={"text": "hi"})
        return [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: {")]

    def test_stream_http_error_is_generic(self) -> None:
        events = self._stream_events(lambda req: httpx.Response(500, text="Traceback at /srv/tts-internal-host"))
        self.assertEqual(events, [{"error": "TTS engine error", "status": 500, "chunk_index": 0}])

    def test_stream_other_error_is_generic(self) -> None:
        events = self._stream_events(lambda req: httpx.Response(200, text="not json"))
        self.assertEqual(events, [{"error": "TTS engine error", "chunk_index": 0}])

    def test_stream_falls_back_when_rehost_unreachable(self) -> None:
        # pack-agent-composer-027f05b148: resolved must not be pinned before _rehost_audio_url succeeds.
        seen_hosts: list[str] = []

        def handler(req):
            seen_hosts.append(req.url.host)
            if req.url.host == "tts-internal-host":
                return httpx.Response(200, json={"audio_url": f"{BASE}/a.wav"})
            return httpx.Response(200, json={"audio_url": f"{ALT}/b.wav"})

        async def fake_rehost(audio_url, base_url):
            if "tts-internal-host" in base_url:
                raise httpx.ConnectError("rehost down")
            return f"https://media.example/{audio_url.rsplit('/', 1)[-1]}"

        self._route(handler)
        with patch.object(voice, "tts_engine_chain", lambda e: [("tts", BASE), ("alt", ALT)]), \
                patch.object(voice, "_rehost_audio_url", fake_rehost):
            r = self.client.post("/api/voice/synthesise/stream", json={"text": "One. Two."})
        events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: {")]
        self.assertEqual(seen_hosts, ["tts-internal-host", "fallback-host", "fallback-host"])
        self.assertEqual([e["engine"] for e in events], ["alt", "alt"])
        self.assertEqual([e["audio_url"] for e in events], ["https://media.example/b.wav"] * 2)


class PcmCleanupTests(_Base):
    def test_cleanup_attached_as_background_task(self) -> None:
        import asyncio

        self._route(lambda req: httpx.Response(200, content=b"\x00" * 8))

        async def run():
            with patch.object(voice, "tts_engine_chain", lambda e: [("tts", BASE)]):
                resp = await voice.synthesise_pcm(voice.SynthesiseRequest(text="hi"))
            # The body is never iterated (client went away before sending).
            self.assertIsNotNone(resp.background)
            await resp.background()
            await resp.background()  # idempotent

        asyncio.run(run())
        self.assertEqual(self.closed, ["client"])

    def test_client_closed_even_if_upstream_close_raises(self) -> None:
        import asyncio

        class _Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"\x00" * 8

            async def aclose(self):
                raise httpx.ReadError("connection reset while draining")

        self._route(lambda req: httpx.Response(200, stream=_Stream()))

        async def run():
            with patch.object(voice, "tts_engine_chain", lambda e: [("tts", BASE)]):
                resp = await voice.synthesise_pcm(voice.SynthesiseRequest(text="hi"))
            with self.assertRaises(httpx.ReadError):
                await resp.background()

        asyncio.run(run())
        self.assertEqual(self.closed, ["client"])

    def test_streamed_body_closes_once(self) -> None:
        self._route(lambda req: httpx.Response(200, content=b"\x00" * 8))
        with patch.object(voice, "tts_engine_chain", lambda e: [("tts", BASE)]):
            r = self.client.post("/api/voice/synthesise/pcm", json={"text": "hi"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.content, b"\x00" * 8)
        self.assertEqual(self.closed, ["client"])


    def test_pcm_falls_back_when_an_engine_answers_404_or_5xx(self) -> None:
        for status in (404, 503):
            seen = []

            def handler(req):
                seen.append(req.url.host)
                if req.url.host == "tts-internal-host":
                    return httpx.Response(status, text="no stream here")
                return httpx.Response(200, content=b"\x01" * 8)

            self._route(handler)
            with patch.object(voice, "tts_engine_chain", lambda e: [("tts", BASE), ("alt", ALT)]):
                r = self.client.post("/api/voice/synthesise/pcm", json={"text": "hi"})
            self.assertEqual(r.status_code, 200, (status, r.text))
            self.assertEqual(r.content, b"\x01" * 8)
            self.assertEqual(seen, ["tts-internal-host", "fallback-host"])

    def test_pcm_last_engine_error_is_relayed(self) -> None:
        self._route(lambda req: httpx.Response(503, text="busy"))
        with patch.object(voice, "tts_engine_chain", lambda e: [("tts", BASE), ("alt", ALT)]):
            r = self.client.post("/api/voice/synthesise/pcm", json={"text": "hi"})
        self.assertEqual(r.status_code, 503)

    def test_pcm_bad_request_is_not_retried(self) -> None:
        seen = []

        def handler(req):
            seen.append(req.url.host)
            return httpx.Response(422, text="bad")

        self._route(handler)
        with patch.object(voice, "tts_engine_chain", lambda e: [("tts", BASE), ("alt", ALT)]):
            r = self.client.post("/api/voice/synthesise/pcm", json={"text": "hi"})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(seen, ["tts-internal-host"])


class PacedFetchTests(_Base):
    def test_unreachable_audio_host_tries_next_engine(self) -> None:
        import asyncio

        def handler(req):
            if req.url.path == "/synthesise":
                return httpx.Response(200, json={"audio_url": f"http://{req.url.host}:8031/a.wav"})
            if req.url.host == "tts-internal-host":
                raise httpx.ConnectError("down", request=req)
            return httpx.Response(200, content=_wav())

        self._route(handler)
        uploaded = []

        class _S3:
            def put_object(self, **kw):
                uploaded.append(kw)

        with patch.object(voice, "_voice_s3", lambda: _S3()):
            data = asyncio.run(
                voice._synthesise_paced([("tts", BASE), ("alt", ALT)], {}, ["One.", "Two."], 100)
            )
        self.assertEqual(data["engine"], "alt")
        self.assertEqual(len(uploaded), 1)

    def test_audio_fetch_http_error_degrades_to_single_shot(self) -> None:
        def handler(req):
            if req.url.path == "/synthesise":
                return httpx.Response(200, json={"audio_url": f"{BASE}/a.wav", "duration": 1})
            return httpx.Response(404)

        self._route(handler)
        with patch.object(voice, "VOICE_S3_REHOST", True), patch.object(
            voice, "VOICE_S3_PUBLIC_URL", BASE
        ), patch.object(voice, "tts_engine_chain", lambda e: [("tts", BASE)]):
            r = self.client.post("/api/voice/synthesise", json={"text": "One. Two.", "pause_ms": 100})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertNotIn("paced", r.json())


class RehostOriginTests(unittest.TestCase):
    """#81: echo's engines write to their own buckets on the same MinIO; those URLs are already reachable."""

    def _rehost(self, url):
        import asyncio

        fetched = []

        def handler(req):
            fetched.append(str(req.url))
            return httpx.Response(200, content=b"RIFF")

        class _Client(_RealAsyncClient):
            def __init__(self, *a, **kw):
                kw["transport"] = httpx.MockTransport(handler)
                super().__init__(*a, **kw)

        class _S3:
            def put_object(self, **kw):
                pass

        with patch.object(voice, "VOICE_S3_REHOST", True), \
                patch.object(voice, "VOICE_S3_PUBLIC_URL", "http://minio:9000/voice"), \
                patch.object(voice.httpx, "AsyncClient", _Client), \
                patch.object(voice, "_voice_s3", lambda: _S3()):
            return asyncio.run(voice._rehost_audio_url(url, "http://miso-host:8034")), fetched

    def test_another_bucket_on_the_same_store_is_served_as_is(self) -> None:
        url = "http://minio:9000/voice-xtts/generated/voice/a.wav"
        self.assertEqual(self._rehost(url), (url, []))

    def test_another_host_is_rehosted(self) -> None:
        out, fetched = self._rehost("http://miso-host:8034/media/a.wav")
        self.assertTrue(out.startswith("http://minio:9000/voice/generated/voice/"), out)
        self.assertEqual(fetched, ["http://miso-host:8034/media/a.wav"])

    def test_a_prefix_lookalike_origin_is_not_the_store(self) -> None:
        for url in ("http://minio:90001/voice/a.wav", "http://minio:9000.evil.example/voice/a.wav"):
            with self.subTest(url=url):
                self.assertEqual(self._rehost(url), (url, []))


class AudioFetchTests(unittest.TestCase):
    """pack-agent-composer-e2290fc49c: the audio_url an engine answers with is fetched and published, so it must not
    reach the cloud metadata address, spelled out or behind a name, nor (pack-agent-composer-196cf8aadf) any host that
    isn't a configured engine, the voice store or listed in VOICE_AUDIO_ALLOWED_HOSTS."""

    def _synthesise(self, audio_url: str, pause_ms: int = 0, content_type: str = "audio/wav", allowed: str = "",
                    body: bytes = b"secret", max_bytes: int | None = None, extra_headers: dict | None = None,
                    timeout: float | None = None):
        from app.repair import url_policy

        sent = []
        keys = self.keys = []

        async def send(transport, request):  # below the pinning: what would leave the machine
            sent.append(str(request.url))
            if request.url.path == "/synthesise":
                return httpx.Response(200, json={"audio_url": audio_url, "duration": 1})
            return httpx.Response(200, content=body, headers={"content-type": content_type, **(extra_headers or {})})

        async def resolve(host, port):
            return ["169.254.169.254"] if host == "rebind.example" else ["192.168.1.20"]

        class _S3:
            def put_object(self, **kw):
                sent.append("published as " + kw["ContentType"])
                keys.append(kw["Key"])

        app = FastAPI()
        app.include_router(voice.router)
        app.dependency_overrides[get_db] = lambda: None
        app.dependency_overrides[require_user] = lambda: AuthContext(user_id="u", via="dev")
        with patch.object(voice, "VOICE_S3_REHOST", True), \
                patch.object(voice, "VOICE_S3_PUBLIC_URL", "http://minio:9000/voice"), \
                patch.object(voice, "VOICE_S3_ENDPOINT_URL", "http://minio:9000"), \
                patch.object(voice, "VOICE_AUDIO_ALLOWED_HOSTS", allowed, create=True), \
                patch.object(voice, "VOICE_AUDIO_MAX_BYTES", max_bytes if max_bytes is not None else voice.VOICE_AUDIO_MAX_BYTES, create=True), \
                patch.object(voice, "TTS_ENGINES", {"tts": BASE}), \
                patch.object(voice, "XTTS_TTS_URL", ""), \
                patch.object(voice, "tts_engine_chain", lambda e: [("tts", BASE)]), \
                patch.object(voice, "_voice_s3", lambda: _S3()), \
                patch.object(voice, "VOICE_TIMEOUT", timeout if timeout is not None else voice.VOICE_TIMEOUT), \
                patch.object(url_policy, "_resolve", resolve), \
                patch.object(httpx.AsyncHTTPTransport, "handle_async_request", send):
            r = TestClient(app).post("/api/voice/synthesise", json={"text": "One. Two.", "pause_ms": pause_ms})
        return r, [u for u in sent if not u.endswith("/synthesise")]

    def test_a_link_local_audio_url_is_never_fetched(self) -> None:
        for url in ("http://169.254.169.254/latest/meta-data/", "http://rebind.example/latest/meta-data/"):
            # Paced speech is stitched here, so an engine whose audio can't be fetched counts as unreachable.
            for pause_ms, status in ((0, 200), (100, 503)):
                with self.subTest(url=url, pause_ms=pause_ms):
                    r, sent = self._synthesise(url, pause_ms, allowed="169.254.169.254,rebind.example")
                    self.assertEqual((r.status_code, sent), (status, []), r.text)

    def test_an_unlisted_host_is_never_fetched(self) -> None:
        for url in (
            "http://qdrant:6333/collections",
            "http://minio:6333/collections",  # another service on the store's machine
            "http://tts-internal-host:11434/api/tags",  # and on the engine's
            "http://tts-internal-host:8031@qdrant:6333/collections",
            "http://127.0.0.1:9150/health",
        ):
            for pause_ms in (0, 100):
                r, sent = self._synthesise(url, pause_ms)
                self.assertEqual((r.status_code, sent), (200, []), f"{url} pause_ms={pause_ms}: {r.text}")
                self.assertEqual(r.json()["audio_url"], url)

    def test_the_engines_own_audio_is_rehosted(self) -> None:
        r, sent = self._synthesise(f"{BASE}/media/a.wav?sig=1")
        self.assertTrue(r.json()["audio_url"].startswith("http://minio:9000/voice/generated/voice/"), r.text)
        self.assertEqual(sent, ["http://192.168.1.20:8031/media/a.wav?sig=1", "published as audio/wav"])

    def test_a_listed_lan_audio_url_is_rehosted(self) -> None:
        r, sent = self._synthesise("http://miso-host:8034/media/a.wav", allowed="miso-host:8034")
        self.assertTrue(r.json()["audio_url"].startswith("http://minio:9000/voice/generated/voice/"), r.text)
        self.assertEqual(sent, ["http://192.168.1.20:8034/media/a.wav", "published as audio/wav"])

    def test_an_oversized_audio_body_is_not_published(self) -> None:
        # Re-hosting is best-effort: an oversized clip is left at the engine URL.
        # Paced speech stitches here, so an oversized fetch falls back to a single-shot render.
        for pause_ms in (0, 100):
            with self.subTest(pause_ms=pause_ms):
                r, sent = self._synthesise(
                    f"{BASE}/media/a.wav", pause_ms, body=b"0123456789", max_bytes=8,
                )
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json()["audio_url"], f"{BASE}/media/a.wav")
                self.assertNotIn("published as audio/wav", sent)

    def test_a_compressed_audio_body_is_rehosted(self) -> None:
        r, sent = self._synthesise(
            f"{BASE}/media/a.wav", body=gzip.compress(b"secret"), extra_headers={"content-encoding": "gzip"},
        )
        self.assertTrue(r.json()["audio_url"].startswith("http://minio:9000/voice/generated/voice/"), r.text)
        self.assertEqual(sent[-1], "published as audio/wav")

    def test_a_trickling_audio_body_is_given_up_on(self) -> None:
        # Each chunk arrives in time for a per-read timeout; the download as a whole does not.
        async def trickle():
            for _ in range(20):
                await asyncio.sleep(0.05)
                yield b"x"

        r, sent = self._synthesise(f"{BASE}/media/a.wav", body=trickle(), timeout=0.2)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["audio_url"], f"{BASE}/media/a.wav")
        self.assertNotIn("published as audio/wav", sent)

    def test_only_an_audio_type_is_published(self) -> None:
        for sent_as, published in (("audio/mpeg", "audio/mpeg"), ("text/html", "audio/wav"), ("image/svg+xml", "audio/wav")):
            with self.subTest(sent_as=sent_as):
                _, sent = self._synthesise(f"{BASE}/media/a.wav", content_type=sent_as)
                self.assertEqual(sent[-1], "published as " + published)


    def test_published_type_is_normalised_and_the_key_matches_it(self) -> None:
        for sent_as, published, ext in (
            ("audio/mpeg", "audio/mpeg", "mp3"),
            ("Audio/OGG; codecs=opus", "audio/ogg", "ogg"),
            ("audio/x-wav", "audio/wav", "wav"),
            ("audio/x-aac", "audio/aac", "aac"),
            ("audio/opus", "audio/ogg", "ogg"),
            ("audio/mpeg; name=\"été\"".encode(), "audio/mpeg", "mp3"),  # #278: a UnicodeEncodeError
            ("application/octet-stream", "audio/wav", "wav"),
        ):
            with self.subTest(sent_as=sent_as):
                _, sent = self._synthesise(f"{BASE}/media/a", content_type=sent_as)
                self.assertEqual(sent[-1], "published as " + published)
                self.assertTrue(self.keys[-1].endswith("." + ext), self.keys)

    def test_an_unlisted_audio_type_keeps_the_engine_url(self) -> None:
        # #278: it was published as audio/wav with a .wav key, which no player can decode.
        r, sent = self._synthesise(f"{BASE}/media/a", content_type="audio/x-made-up")
        self.assertEqual(r.json()["audio_url"], f"{BASE}/media/a")
        self.assertFalse([s for s in sent if s.startswith("published")], sent)


class EightBitSilenceTests(unittest.TestCase):
    def test_8bit_gap_is_unsigned_midpoint(self) -> None:
        out, _ = voice._concat_wavs_with_gaps([_wav(width=1), _wav(width=1)], 10)
        with wave.open(io.BytesIO(out), "rb") as w:
            frames = w.readframes(w.getnframes())
        self.assertEqual(set(frames), {0x80})

    def test_16bit_gap_is_zero(self) -> None:
        out, _ = voice._concat_wavs_with_gaps([_wav(), _wav()], 10)
        with wave.open(io.BytesIO(out), "rb") as w:
            frames = w.readframes(w.getnframes())
        self.assertIn(b"\x00\x00" * 10, frames)


if __name__ == "__main__":
    unittest.main()
