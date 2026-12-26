"""Voice clone proxy: companion_id is one safe path segment, overwrites are guarded here, clip uploads are bounded.

No network: httpx.AsyncClient is replaced by a recorder.
"""

import asyncio
import contextlib
import io
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.testclient import TestClient

from app import auth
from app.db import get_db
from app.models.schemas import AuthContext
from app.routers import voice
from tests.clone_db import CloneDb

BASE = "http://tts:8031"


class _Resp:
    def __init__(self, payload=None, status: int = 200):
        self._payload = payload if payload is not None else {}
        self.status_code = status
        self.content = b"zip"
        self.text = ""
        self.headers = {}

    async def aiter_bytes(self):
        yield self.content

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx

            req = httpx.Request("GET", BASE)
            raise httpx.HTTPStatusError("err", request=req, response=httpx.Response(self.status_code, request=req))

    def json(self):
        return self._payload


def _recorder(listing=None, listing_status: int = 200, missing: str = ""):
    """``missing``: a clone id the engine answers 404 for."""
    calls: list[tuple[str, str]] = []

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, **kw):
            calls.append(("GET", url))
            if url == f"{BASE}/clones":
                return _Resp({"clones": listing or []}, listing_status)
            return _Resp(status=404 if url == f"{BASE}/clones/{missing}/download" else 200)

        async def delete(self, url, **kw):
            calls.append(("DELETE", url))
            return _Resp({"deleted": True})

        def stream(self, method, url, **kw):
            client = self

            class _Ctx:
                async def __aenter__(self):
                    return await client.get(url, **kw)

                async def __aexit__(self, *exc):
                    return False

            return _Ctx()

        async def post(self, url, files=None, data=None, **kw):
            calls.append(("POST", url))
            return _Resp({"voice_clone_id": "x"})

    return _Client, calls


class _Base(unittest.TestCase):
    bypass = False

    def setUp(self) -> None:
        app = FastAPI()
        app.include_router(voice.router)
        app.dependency_overrides[get_db] = CloneDb(self).get_db
        self.client = TestClient(app)
        for p in (
            patch.object(auth, "DEV_AUTH_BYPASS", self.bypass),
            patch.object(voice, "TTS_ENGINES", {"tts": BASE}),
            patch.object(voice, "_tts_base", lambda engine: BASE),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _with(self, listing=None, listing_status: int = 200, missing: str = ""):
        client_cls, calls = _recorder(listing, listing_status, missing)
        p = patch.object(voice.httpx, "AsyncClient", client_cls)
        p.start()
        self.addCleanup(p.stop)
        return calls


class CompanionIdTests(_Base):
    bypass = True

    def test_download_refuses_query_injection(self) -> None:
        calls = self._with()
        r = self.client.get("/api/voice/clones/x%3Fa%3D1%23/download")
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(calls, [])

    def test_download_refuses_dot_segments(self) -> None:
        calls = self._with()
        r = self.client.get("/api/voice/clones/%2E%2E/download")
        self.assertIn(r.status_code, (400, 404), r.text)
        self.assertEqual(calls, [])

    def test_download_refuses_trailing_newline(self) -> None:
        # ``$`` matches before a final newline; it must not reach the upstream path or
        # the Content-Disposition header (header injection).
        calls = self._with()
        r = self.client.get("/api/voice/clones/alice%0A/download")
        self.assertEqual(r.status_code, 400, r.text)
        self.assertNotIn("\n", r.headers.get("content-disposition", ""))
        self.assertEqual(calls, [])

    def test_download_filename_is_the_validated_id(self) -> None:
        self._with()
        r = self.client.get("/api/voice/clones/alice_2-b/download")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers["content-disposition"], 'attachment; filename="alice_2-b.zip"')

    def test_delete_refuses_query_injection(self) -> None:
        calls = self._with()
        r = self.client.delete("/api/voice/clones/x%3Fforce%3D1")
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(calls, [])

    def test_segment_validation(self) -> None:
        self.assertEqual(voice._companion_segment("alice_2-b"), "alice_2-b")
        for bad in ("..", ".", "", "a/b", "a?b", "a#b", "a b", "x" * 65, "a\n", 'a"', "a;b", "\u00e9"):
            with self.assertRaises(voice.HTTPException, msg=bad):
                voice._companion_segment(bad)

    def test_valid_ids_reach_the_clone_route(self) -> None:
        calls = self._with()
        self.assertEqual(self.client.get("/api/voice/clones/alice/download").status_code, 200)
        self.assertEqual(self.client.delete("/api/voice/clones/alice").status_code, 200)
        self.assertEqual(calls, [("GET", f"{BASE}/clones/alice/download"), ("DELETE", f"{BASE}/clones/alice")])


class CloneNeedsAuthTests(_Base):
    bypass = False

    def test_new_clone_needs_auth(self) -> None:
        # A clone is biometric data written into the engine's store, like import.
        calls = self._with(listing=[{"companion_id": "bob"}])
        r = self.client.post("/api/voice/clone", files={"audio": ("a.wav", b"RIFF0000", "audio/wav")},
                             data={"voice_name": "Alice"})
        self.assertEqual(r.status_code, 401, r.text)
        self.assertEqual(calls, [])


class OverwriteGuardTests(_Base):
    bypass = True
    files = {"audio": ("a.wav", b"RIFF0000", "audio/wav")}

    def _clone(self, **data):
        return self.client.post("/api/voice/clone", files=self.files, data={"voice_name": "Alice"} | data)

    def test_existing_clone_is_409_without_replace(self) -> None:
        calls = self._with(listing=[{"companion_id": "alice"}])
        r = self._clone()
        self.assertEqual(r.status_code, 409, r.text)
        self.assertNotIn(("POST", f"{BASE}/clone-voice"), calls)

    def test_existing_clone_via_explicit_id_is_409(self) -> None:
        calls = self._with(listing=[{"companion_id": "bob"}])
        r = self._clone(companion_id="bob")
        self.assertEqual(r.status_code, 409, r.text)
        self.assertNotIn(("POST", f"{BASE}/clone-voice"), calls)

    def test_new_clone_reaches_the_engine(self) -> None:
        calls = self._with(listing=[{"companion_id": "bob"}], missing="alice")
        r = self._clone()
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn(("POST", f"{BASE}/clone-voice"), calls)

    def test_bad_explicit_companion_id_is_400(self) -> None:
        calls = self._with()
        r = self._clone(companion_id="../x")
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(calls, [])


class ClipLimitTests(_Base):
    bypass = True

    def test_too_many_clips_is_413(self) -> None:
        calls = self._with()
        files = [("audio", (f"{i}.wav", b"RIFF", "audio/wav")) for i in range(3)]
        with patch.object(voice, "VOICE_MAX_CLIPS", 2):
            r = self.client.post("/api/voice/analyze", files=files)
        self.assertEqual(r.status_code, 413, r.text)
        self.assertEqual(calls, [])

    def test_oversized_clip_is_413(self) -> None:
        calls = self._with()
        files = [("audio", ("a.wav", b"R" * 2048, "audio/wav"))]
        with patch.object(voice, "VOICE_CLIP_MAX_BYTES", 1024):
            r = self.client.post("/api/voice/analyze", files=files)
            self.assertEqual(r.status_code, 413, r.text)
            r = self.client.post("/api/voice/clone", files=files, data={"voice_name": "New"})
            self.assertEqual(r.status_code, 413, r.text)
        self.assertNotIn(("POST", f"{BASE}/analyze-clips"), calls)
        self.assertNotIn(("POST", f"{BASE}/clone-voice"), calls)

    def test_clips_within_limits_are_forwarded(self) -> None:
        calls = self._with()
        files = [("audio", ("a.wav", b"RIFF", "audio/wav"))]
        self.assertEqual(self.client.post("/api/voice/analyze", files=files).status_code, 200)
        self.assertIn(("POST", f"{BASE}/analyze-clips"), calls)


class ArchiveLimitTests(_Base):
    bypass = True

    def test_oversized_archive_is_413_and_not_forwarded(self) -> None:
        calls = self._with()
        files = {"archive": ("v.zip", b"P" * 2048, "application/zip")}
        with patch.object(voice, "VOICE_ARCHIVE_MAX_BYTES", 1024, create=True):
            r = self.client.post("/api/voice/clones/import", files=files)
        self.assertEqual(r.status_code, 413, r.text)
        self.assertNotIn(("POST", f"{BASE}/clones/import"), calls)

    def test_archive_within_the_limit_is_forwarded(self) -> None:
        calls = self._with()
        files = {"archive": ("v.zip", b"PK", "application/zip")}
        with patch.object(voice, "VOICE_ARCHIVE_MAX_BYTES", 1024, create=True):
            r = self.client.post("/api/voice/clones/import", files=files)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn(("POST", f"{BASE}/clones/import"), calls)


class SlugFallbackTests(unittest.TestCase):
    def test_nameless_ids_in_the_same_second_differ(self) -> None:
        with patch.object(voice.time, "time", lambda: 1_700_000_000.0):
            ids = {voice._slugify("\u58f0\u97f3") for _ in range(20)}
        self.assertEqual(len(ids), 20)
        for cid in ids:
            self.assertTrue(cid.startswith("voice-"))
            voice._companion_segment(cid)

    def test_named_ids_are_still_slugs(self) -> None:
        self.assertEqual(voice._slugify("Alice Smith!"), "alice-smith")


class AnotherUsersCloneTests(_Base):
    """Ann makes a clone through the route; Bob, signed in too, must not reach it (tests/test_voice_clone_owners.py
    covers the rest)."""

    def test_a_clone_one_user_made_is_out_of_another_users_reach(self) -> None:
        who = {}
        self.client.app.dependency_overrides[auth.require_user] = lambda: AuthContext(via="apikey", **who)
        files, form = {"audio": ("a.wav", b"RIFF0000", "audio/wav")}, {"voice_name": "Alice"}
        who["user_id"] = "ann"
        self._with(missing="alice")
        self.assertEqual(self.client.post("/api/voice/clone", files=files, data=form).status_code, 200)
        who["user_id"] = "bob"
        calls = self._with([{"companion_id": "alice"}])
        self.assertEqual(self.client.get("/api/voice/clones").json(), {"clones": []})
        self.assertEqual(self.client.get("/api/voice/clones/alice/download").status_code, 404)
        self.assertEqual(self.client.delete("/api/voice/clones/alice").status_code, 404)
        r = self.client.post("/api/voice/clone", files=files, data=form | {"replace": "true"})
        self.assertEqual(r.status_code, 403)
        self.assertEqual({c for c in calls if c[1] != f"{BASE}/clones"}, set())  # only the list was read


class ConcurrentCreateTests(unittest.IsolatedAsyncioTestCase):
    """Two creates of one new id at once: the second must see the first, not overwrite it."""

    async def test_concurrent_creates_of_one_id_overwrite_nothing(self) -> None:
        stored: dict[str, int] = {}
        posts: list[str] = []

        class _Engine:
            def __init__(self, *a, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def get(self, url, **kw):
                await asyncio.sleep(0)
                return _Resp({"clones": [{"companion_id": c} for c in stored]})

            @contextlib.asynccontextmanager
            async def stream(self, method, url, **kw):
                yield _Resp(status=200 if url.split("/")[-2] in stored else 404)

            async def post(self, url, files=None, data=None, **kw):
                posts.append(data["companion_id"])
                for _ in range(5):  # a slow engine: the other request runs meanwhile
                    await asyncio.sleep(0)
                stored[data["companion_id"]] = stored.get(data["companion_id"], 0) + 1
                return _Resp({"voice_clone_id": data["companion_id"]})

        owners = CloneDb(self)
        user = AuthContext(user_id="ann", via="apikey")

        async def create():
            audio = [UploadFile(file=io.BytesIO(b"RIFF0000"), filename="a.wav")]
            try:
                async for db in owners.get_db():
                    await voice.clone_voice(audio=audio, voice_name="Alice", companion_id=None,
                                            reference_text="", replace=False, engine=None, user=user, db=db)
                return 200
            except HTTPException as e:
                return e.status_code

        with patch.object(voice, "TTS_ENGINES", {"tts": BASE}), \
                patch.object(voice, "_tts_base", lambda engine: BASE), \
                patch.object(voice.httpx, "AsyncClient", _Engine):
            codes = await asyncio.gather(create(), create())
        self.assertEqual((sorted(codes), posts, stored), ([200, 409], ["alice"], {"alice": 1}))


if __name__ == "__main__":
    unittest.main()


class DownloadSizeCapTests(_Base):
    """A clone download is read as a stream and refused past VOICE_ARCHIVE_MAX_BYTES, never buffered whole."""

    bypass = True

    def _serve(self, chunks, headers=None):
        import httpx

        read: list[int] = []

        async def body():
            for c in chunks:
                read.append(len(c))
                yield c

        def handler(request):
            return httpx.Response(200, headers=headers or {}, content=body())

        real = httpx.AsyncClient

        def client(*a, **kw):
            kw["transport"] = httpx.MockTransport(handler)
            return real(*a, **kw)

        p = patch.object(voice.httpx, "AsyncClient", client)
        p.start()
        self.addCleanup(p.stop)
        return read

    def test_an_archive_over_the_cap_is_a_502_and_reading_stops(self) -> None:
        read = self._serve([b"x" * 600] * 50)
        with patch.object(voice, "VOICE_ARCHIVE_MAX_BYTES", 1000):
            r = self.client.get("/api/voice/clones/alice/download")
        self.assertEqual(r.status_code, 502, r.text)
        self.assertLess(sum(read), 2000)

    def test_a_declared_length_over_the_cap_is_refused(self) -> None:
        self._serve([b"x" * 10], headers={"Content-Length": "999999"})
        with patch.object(voice, "VOICE_ARCHIVE_MAX_BYTES", 1000):
            r = self.client.get("/api/voice/clones/alice/download")
        self.assertEqual(r.status_code, 502, r.text)

    def test_an_archive_within_the_cap_is_relayed(self) -> None:
        self._serve([b"PK", b"\x03\x04", b"rest"])
        with patch.object(voice, "VOICE_ARCHIVE_MAX_BYTES", 1000):
            r = self.client.get("/api/voice/clones/alice/download")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.content, b"PK\x03\x04rest")
