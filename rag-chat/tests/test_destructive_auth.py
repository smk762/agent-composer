"""Destructive voice/pipeline routes reject unauthenticated callers before touching a sidecar."""

import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import auth
from app.db import get_db
from app.routers import pipeline, voice
from tests.clone_db import CloneDb


class DestructiveRoutesNeedAuthTest(unittest.TestCase):
    def setUp(self) -> None:
        app = FastAPI()
        app.include_router(voice.router)
        app.include_router(pipeline.router)
        app.dependency_overrides[get_db] = CloneDb(self).get_db
        self.client = TestClient(app)
        p = patch.object(auth, "DEV_AUTH_BYPASS", False)
        p.start()
        self.addCleanup(p.stop)

    def test_clone_delete_requires_auth(self) -> None:
        self.assertEqual(self.client.delete("/api/voice/clones/abc").status_code, 401)

    def test_clone_import_and_download_require_auth(self) -> None:
        # Clone archives are biometric data and import writes the engine's clone store.
        with patch.object(voice.httpx, "AsyncClient") as upstream:
            files = {"archive": ("v.zip", b"PK", "application/zip")}
            self.assertEqual(self.client.post("/api/voice/clones/import", files=files).status_code, 401)
            self.assertEqual(self.client.get("/api/voice/clones/abc/download").status_code, 401)
            upstream.assert_not_called()

    def test_generative_voice_routes_require_auth(self) -> None:
        # Synthesis, transcription and clip analysis cost GPU time on the engines, and the
        # clone/speaker lists name stored voices: none reaches an engine without a user.
        clip = {"audio": ("a.wav", b"RIFF0000", "audio/wav")}
        calls = [
            ("post", "/api/voice/transcribe", {"files": clip}),
            ("post", "/api/voice/synthesise", {"json": {"text": "hi"}}),
            ("post", "/api/voice/synthesise/stream", {"json": {"text": "hi"}}),
            ("post", "/api/voice/synthesise/pcm", {"json": {"text": "hi"}}),
            ("post", "/api/voice/analyze", {"files": clip}),
            ("get", "/api/voice/clones", {}),
            ("get", "/api/voice/speakers", {}),
            ("get", "/api/voice/health", {}),  # names every engine and says whether it is up
        ]
        with patch.object(voice.httpx, "AsyncClient") as upstream:
            for method, path, kw in calls:
                with self.subTest(path=path):
                    self.assertEqual(getattr(self.client, method)(path, **kw).status_code, 401)
            upstream.assert_not_called()

    def test_metrics_require_auth(self) -> None:
        # The real app: metrics.py is shared with rag-ingest, so main.py is what puts the route behind a user.
        from app.main import app

        client = TestClient(app)
        self.assertEqual(client.get("/metrics").status_code, 401)
        with patch.object(auth, "DEV_AUTH_BYPASS", True):
            r = client.get("/metrics")
        self.assertEqual(r.status_code, 200)
        self.assertIn("# HELP", r.text)

    def test_voice_engine_list_stays_open(self) -> None:
        self.assertEqual(self.client.get("/api/voice/engines").status_code, 200)

    def test_label_replace_requires_auth(self) -> None:
        r = self.client.put("/api/pipeline/labels", json={"labels": ["a"]})
        self.assertEqual(r.status_code, 401)

    def test_model_ops_require_auth(self) -> None:
        for op in ("load", "evict", "unload"):
            with self.subTest(op=op), patch.object(pipeline, "_post") as sidecar:
                self.assertEqual(self.client.post(f"/api/pipeline/{op}").status_code, 401)
                sidecar.assert_not_called()

    def test_model_ops_pass_with_a_user(self) -> None:
        async def fake_post(path, json=None, timeout=None):
            return {"state": "gpu", "path": path}

        with patch.object(pipeline, "_post", fake_post), patch.object(auth, "DEV_AUTH_BYPASS", True):
            for op in ("load", "evict", "unload"):
                r = self.client.post(f"/api/pipeline/{op}")
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json()["path"], f"/model/{op}")

    def test_model_status_stays_open(self) -> None:
        async def fake_get(path, timeout=None):
            return {"state": "unloaded"}

        with patch.object(pipeline, "_get", fake_get):
            self.assertEqual(self.client.get("/api/pipeline/status").status_code, 200)

    def test_clone_requires_auth(self) -> None:
        files = {"audio": ("a.wav", b"RIFF0000", "audio/wav")}
        with patch.object(voice.httpx, "AsyncClient") as upstream:
            for flag in ("false", "true"):
                r = self.client.post("/api/voice/clone", files=files, data={"voice_name": "Alice", "replace": flag})
                self.assertEqual(r.status_code, 401)
            upstream.assert_not_called()

    def test_clone_forwards_replace_to_the_engine(self) -> None:
        sent = []

        class _Resp:
            def raise_for_status(self):
                pass

            def json(self):
                return {"voice_clone_id": "voice_clones/alice/prompt.pt"}

        class _Client:
            def __init__(self, *a, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, files=None, data=None, **kw):
                sent.append(data)
                return _Resp()

        files = {"audio": ("a.wav", b"RIFF0000", "audio/wav")}
        with patch.object(voice, "TTS_ENGINES", {"tts": "http://tts:8031"}), \
                patch.object(voice, "_tts_base", lambda engine: "http://tts:8031"), \
                patch.object(voice.httpx, "AsyncClient", _Client), patch.object(auth, "DEV_AUTH_BYPASS", True):
            for flag, expected in (("false", "false"), ("true", "true")):
                r = self.client.post("/api/voice/clone", files=files, data={"voice_name": "Alice", "replace": flag})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(sent[-1]["replace"], expected)
                self.assertEqual(sent[-1]["companion_id"], "alice")

