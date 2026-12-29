"""PUT /api/pipeline/labels changes the labels every user classifies with, using ARGUS_ADMIN_TOKEN: it takes an
admin user, and with no token configured nothing is sent to ModernBERT."""

import os
import unittest
from unittest import mock

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import auth
from app.models.schemas import AuthContext
from app.routers import pipeline

_real_client = httpx.AsyncClient


class PipelineAdminTests(unittest.TestCase):
    def setUp(self) -> None:
        self.user = AuthContext(user_id="alice@example.com", via="apikey")
        self.sent: list[httpx.Request] = []
        app = FastAPI()
        app.include_router(pipeline.router)
        app.dependency_overrides[auth.require_user] = lambda: self.user
        self.client = TestClient(app)

        def sidecar(request: httpx.Request) -> httpx.Response:
            self.sent.append(request)
            return httpx.Response(200, json={"labels": ["joy"], "state": "gpu"})

        def client(**kw):
            return _real_client(**kw, transport=httpx.MockTransport(sidecar))

        self._patch(pipeline.httpx, "AsyncClient", client)
        self._patch(pipeline, "ARGUS_ADMIN_TOKEN", "s3cret")
        env_patch = mock.patch.dict(os.environ, {"ARGUS_PLAIN_HTTP_KEY_HOSTS": "modernbert"})
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def _patch(self, target, name, value, **kw) -> None:
        patcher = mock.patch.object(target, name, value, **kw)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _put(self) -> httpx.Response:
        return self.client.put("/api/pipeline/labels", json={"labels": ["joy"]})

    def test_a_user_who_is_not_an_admin_cannot_replace_the_labels(self) -> None:
        # pack-agent-composer-4b69f7aeb7
        for admins in (frozenset(), frozenset({"bob@example.com"})):
            with self.subTest(admins=admins), mock.patch.object(auth, "RAG_CHAT_ADMIN_USERS", admins, create=True):
                self.assertEqual(self._put().status_code, 403)
        self.assertEqual(self.sent, [])

    def test_an_admin_and_the_dev_bypass_can(self) -> None:
        self._patch(auth, "RAG_CHAT_ADMIN_USERS", frozenset({"alice@example.com"}), create=True)
        for user in (AuthContext(user_id="Alice@Example.com", via="access"), AuthContext(user_id="dev", via="dev")):
            self.user = user
            self.assertEqual(self._put().status_code, 200)
        self.assertEqual([r.headers["authorization"] for r in self.sent], ["Bearer s3cret"] * 2)

    def test_unicode_lookalike_identities_are_not_admins(self) -> None:
        # pack-agent-composer-2db22d84cd: casefold() maps KELVIN SIGN to 'k', long s to 's', ß to 'ss'.
        self._patch(auth, "RAG_CHAT_ADMIN_USERS", frozenset({"kevin@example.com", "session@example.com"}), create=True)
        lookalikes = (
            "\u212Aevin@example.com",  # KELVIN SIGN + evin@…
            "\u017Fession@example.com",  # LATIN SMALL LETTER LONG S + ession@…
            "se\u00dfion@example.com",  # ß folds to 'ss'
        )
        for user_id in lookalikes:
            with self.subTest(user_id=user_id):
                self.user = AuthContext(user_id=user_id, via="access")
                self.assertEqual(self._put().status_code, 403)
        self.assertEqual(self.sent, [])

    def test_without_an_admin_token_nothing_is_sent(self) -> None:
        # pack-agent-composer-0a43b61fee: the write used to go out with no credentials.
        self._patch(auth, "RAG_CHAT_ADMIN_USERS", frozenset({"alice@example.com"}), create=True)
        self._patch(pipeline, "ARGUS_ADMIN_TOKEN", "")
        self.assertEqual(self._put().status_code, 503)
        for op in ("load", "evict", "unload"):
            self.assertEqual(self.client.post(f"/api/pipeline/{op}").status_code, 503)
        self.assertEqual(self.sent, [])

    def test_plain_http_unlisted_host_refuses_admin_calls(self) -> None:
        # pack-agent-composer-51963be073: ARGUS_ADMIN_TOKEN must not leave over plain http
        # unless the host is loopback or listed in ARGUS_PLAIN_HTTP_KEY_HOSTS.
        self._patch(auth, "RAG_CHAT_ADMIN_USERS", frozenset({"alice@example.com"}), create=True)
        with mock.patch.dict(os.environ, {"ARGUS_PLAIN_HTTP_KEY_HOSTS": ""}), \
                mock.patch.object(pipeline, "MODERNBERT_URL", "http://modernbert.lan:7998"):
            r = self._put()
            self.assertEqual(r.status_code, 503)
            self.assertIn("ARGUS_PLAIN_HTTP_KEY_HOSTS", r.json()["detail"])
            for op in ("load", "evict", "unload"):
                r = self.client.post(f"/api/pipeline/{op}")
                self.assertEqual(r.status_code, 503, op)
            self.assertEqual(self.sent, [])

            for allowed_url in ("https://modernbert.lan:7998", "http://127.0.0.1:7998"):
                with mock.patch.object(pipeline, "MODERNBERT_URL", allowed_url):
                    self.assertEqual(self._put().status_code, 200, allowed_url)
            self.assertEqual([req.headers["authorization"] for req in self.sent], ["Bearer s3cret"] * 2)


if __name__ == "__main__":
    unittest.main()
