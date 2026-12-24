"""Browser UI pages authenticate via an HttpOnly SameSite=Lax session cookie instead of storing
the bearer API key in localStorage (pack-agent-composer-6a26ab39be), with CSRF protection on
cookie-authenticated mutating requests while keeping Authorization: Bearer callers unchanged.
"""

import unittest
from unittest import mock

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from app import auth
from app.db import get_db
from app.models.orm import ApiKey
from app.routers import api_keys, ui


class UiNoLocalStorageKeyTests(unittest.TestCase):
    def test_ui_pages_never_store_or_read_api_key_in_localstorage(self) -> None:
        with mock.patch.object(ui, "WHISPER_URL", "http://whisper"), \
                mock.patch.object(ui, "TTS_URL", "http://tts"):
            pages = {
                name: getattr(ui, name)().body.decode("utf-8")
                for name in (
                    "pipeline_ui",
                    "chat_ui",
                    "api_keys_ui",
                    "history_ui",
                    "generate_ui",
                    "guard_ui",
                    "voice_ui",
                    "voice_clone_ui",
                )
            }
            index_html = ui.index_ui().body.decode("utf-8")
        for name, html in pages.items():
            with self.subTest(page=name):
                self.assertNotIn('localStorage.getItem("rag_api_key")', html)
                self.assertNotIn("localStorage.getItem('rag_api_key')", html)
                self.assertNotIn('localStorage.setItem("rag_api_key"', html)
                self.assertNotIn("localStorage.setItem('rag_api_key'", html)
                self.assertIn('localStorage.removeItem("rag_api_key")', html)
                self.assertIn("X-Requested-With", html)
        self.assertNotIn('localStorage.getItem("rag_api_key")', index_html)
        self.assertNotIn("localStorage.getItem('rag_api_key')", index_html)
        self.assertIn('localStorage.removeItem("rag_api_key")', index_html)
        # clearKeySession must check r.ok before claiming logout succeeded.
        clear_fn = pages["api_keys_ui"].split("async function clearKeySession()", 1)[1].split("async function loadKeys()", 1)[0]
        self.assertIn("if (!r.ok)", clear_fn)


class SessionCookieAuthTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with self.engine.begin() as conn:
            await conn.run_sync(ApiKey.__table__.create)
        self.Session = sessionmaker(self.engine, class_=AsyncSession, expire_on_commit=False)

        async with self.Session() as db:
            self.key_row, self.secret = await auth.issue_api_key(db, "alice@example.com", "browser")

        app = FastAPI()
        app.include_router(api_keys.router)

        @app.get("/protected")
        async def protected_get(ctx=Depends(auth.require_user)):
            return {"user_id": ctx.user_id, "via": ctx.via}

        @app.post("/protected")
        async def protected_post(ctx=Depends(auth.require_user)):
            return {"user_id": ctx.user_id, "via": ctx.via}

        @app.put("/protected")
        async def protected_put(ctx=Depends(auth.require_user)):
            return {"user_id": ctx.user_id, "via": ctx.via}

        @app.delete("/protected")
        async def protected_delete(ctx=Depends(auth.require_user)):
            return {"user_id": ctx.user_id, "via": ctx.via}

        async def override_db():
            async with self.Session() as session:
                yield session

        app.dependency_overrides[get_db] = override_db
        self.direct_app = app
        # As uvicorn serves it with the peer in FORWARDED_ALLOW_IPS ("testclient" is TestClient's address).
        self.app = ProxyHeadersMiddleware(app, trusted_hosts="testclient")
        self.bypass_patch = mock.patch.object(auth, "DEV_AUTH_BYPASS", False)
        self.bypass_patch.start()
        self.addCleanup(self.bypass_patch.stop)

    async def asyncTearDown(self) -> None:
        await self.engine.dispose()

    def _login_cookie(self, client: TestClient, forwarded_proto: str) -> str:
        r = client.post("/api-keys/session", json={"api_key": self.secret},
                        headers={"X-Requested-With": "XMLHttpRequest", "X-Forwarded-Proto": forwarded_proto})
        self.assertEqual(r.status_code, 200, r.text)
        return r.headers["set-cookie"]

    def test_a_client_cannot_drop_secure_from_the_cookie_over_https(self) -> None:
        # pack-agent-composer-93b87da204: the header alone used to decide the key cookie's Secure flag.
        client = TestClient(self.direct_app, base_url="https://testserver")
        self.assertIn("Secure", self._login_cookie(client, "http"))

    def test_an_untrusted_peers_forwarded_proto_is_ignored(self) -> None:
        # pack-agent-composer-0edffebaf6
        for app in (self.direct_app, ProxyHeadersMiddleware(self.direct_app, trusted_hosts="172.16.0.0/12")):
            self.assertNotIn("Secure", self._login_cookie(TestClient(app), "https"))
        r = TestClient(self.direct_app).post(
            "/api-keys/session", json={"api_key": self.secret},
            headers={"X-Requested-With": "x", "X-Forwarded-Proto": "https", "Origin": "https://testserver"})
        self.assertEqual(r.status_code, 403)

    def test_session_cookie_lifecycle_and_httponly_attributes(self) -> None:
        client = TestClient(self.app)
        csrf = {"X-Requested-With": "XMLHttpRequest"}

        # Unauthenticated session status reports false with no-store + Vary: Cookie.
        r = client.get("/api-keys/session")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers.get("cache-control"), "no-store")
        self.assertIn("Cookie", r.headers.get("vary", ""))
        self.assertEqual(r.json(), {"authenticated": False, "prefix": None, "user_id": None})

        # Invalid or oversized API key is refused.
        r = client.post("/api-keys/session", json={"api_key": "bad.key"}, headers=csrf)
        self.assertEqual(r.status_code, 401)
        self.assertEqual(r.headers.get("cache-control"), "no-store")
        r = client.post("/api-keys/session", json={"api_key": "a" * 300}, headers=csrf)
        self.assertEqual(r.status_code, 422)

        # Valid API key sets an HttpOnly SameSite=Lax cookie (Secure under HTTPS).
        r = client.post(
            "/api-keys/session",
            json={"api_key": self.secret},
            headers={**csrf, "X-Forwarded-Proto": "https"},
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers.get("cache-control"), "no-store")
        body = r.json()
        self.assertEqual(body, {"authenticated": True, "prefix": self.key_row.prefix, "user_id": "alice@example.com"})
        self.assertNotIn(self.secret, r.text)
        set_cookie = r.headers.get("set-cookie", "")
        self.assertIn("rag_api_session=", set_cookie)
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("samesite=lax", set_cookie.lower())
        self.assertIn("Secure", set_cookie)

        # Clearing over HTTPS includes matching HttpOnly/SameSite/Secure/Max-Age=0 attributes.
        r = client.delete("/api-keys/session", headers={**csrf, "X-Forwarded-Proto": "https"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers.get("cache-control"), "no-store")
        clear_cookie = r.headers.get("set-cookie", "")
        self.assertIn("rag_api_session=", clear_cookie)
        self.assertIn("Max-Age=0", clear_cookie)
        self.assertIn("HttpOnly", clear_cookie)
        self.assertIn("samesite=lax", clear_cookie.lower())
        self.assertIn("Secure", clear_cookie)

        # Re-set over plain HTTP for TestClient's http://testserver cookie jar.
        r = client.post("/api-keys/session", json={"api_key": self.secret}, headers=csrf)
        self.assertEqual(r.status_code, 200)

        # Session status and protected GET/POST/PUT/DELETE authenticate via the HttpOnly cookie.
        r = client.get("/api-keys/session")
        self.assertEqual(r.json()["authenticated"], True)
        self.assertNotIn(self.secret, r.text)

        for method in ("GET", "POST", "PUT", "DELETE"):
            r = client.request(method, "/protected", headers=csrf if method != "GET" else None)
            self.assertEqual(r.status_code, 200, method)
            self.assertEqual(r.json(), {"user_id": "alice@example.com", "via": "apikey"})

        # Clearing the session logs out the browser.
        r = client.delete("/api-keys/session", headers=csrf)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["authenticated"], False)
        self.assertEqual(client.get("/protected").status_code, 401)

    def test_cookie_mutating_requests_enforce_csrf_and_bearer_callers_stay_unchanged(self) -> None:
        client = TestClient(self.app)
        csrf = {"X-Requested-With": "XMLHttpRequest"}

        # Login CSRF on POST /api-keys/session is blocked without X-Requested-With or cross-origin.
        self.assertEqual(client.post("/api-keys/session", json={"api_key": self.secret}).status_code, 403)
        self.assertEqual(
            client.post(
                "/api-keys/session",
                json={"api_key": self.secret},
                headers={**csrf, "Origin": "https://evil.example"},
            ).status_code,
            403,
        )
        self.assertEqual(
            client.post(
                "/api-keys/session",
                json={"api_key": self.secret},
                headers={**csrf, "Sec-Fetch-Site": "cross-site"},
            ).status_code,
            403,
        )

        self.assertEqual(client.post("/api-keys/session", json={"api_key": self.secret}, headers=csrf).status_code, 200)

        # Logout CSRF on DELETE /api-keys/session is blocked without X-Requested-With or cross-origin.
        self.assertEqual(client.delete("/api-keys/session").status_code, 403)
        self.assertEqual(
            client.delete("/api-keys/session", headers={**csrf, "Origin": "https://evil.example"}).status_code,
            403,
        )

        # Cookie POST/PUT/DELETE without X-Requested-With are blocked (403).
        for method in ("POST", "PUT", "DELETE"):
            self.assertEqual(client.request(method, "/protected").status_code, 403, method)

        # Cross-origin, scheme-mismatched, null, or malformed Origin headers are blocked (403).
        bad_origins = [
            {"Origin": "https://evil.example"},
            {"Origin": "http://testserver:443", "X-Forwarded-Proto": "https"},
            {"Origin": "http://testserver:9150", "Host": "testserver:9150", "X-Forwarded-Proto": "https"},
            {"Origin": "null"},
            {"Origin": "http://user@testserver"},
            {"Origin": "http://testserver/path"},
        ]
        for extra in bad_origins:
            with self.subTest(headers=extra):
                self.assertEqual(client.post("/protected", headers={**csrf, **extra}).status_code, 403)

        # Cross-site and same-site Sec-Fetch-Site are blocked (403).
        for site in ("cross-site", "same-site"):
            self.assertEqual(
                client.post("/protected", headers={**csrf, "Sec-Fetch-Site": site}).status_code,
                403,
            )

        # Same-origin Origin + X-Requested-With succeeds.
        self.assertEqual(
            client.post("/protected", headers={**csrf, "Origin": "http://testserver"}).status_code,
            200,
        )
        self.assertEqual(
            client.post(
                "/protected",
                headers={
                    **csrf,
                    "Origin": "https://testserver:9150",
                    "Host": "testserver:9150",
                    "X-Forwarded-Proto": "https",
                },
            ).status_code,
            200,
        )

        # Non-browser Bearer API callers need no cookie or X-Requested-With header.
        bare = TestClient(self.app)
        for method in ("POST", "PUT", "DELETE"):
            r = bare.request(method, "/protected", headers={"Authorization": f"Bearer {self.secret}"})
            self.assertEqual(r.status_code, 200, method)
            self.assertEqual(r.json(), {"user_id": "alice@example.com", "via": "apikey"})

    def test_invalid_cookie_dev_bypass_and_cloudflare_access_precedence(self) -> None:
        client = TestClient(self.app)
        client.cookies.set(auth.API_SESSION_COOKIE, "tampered.secret")

        # Invalid cookie fails closed with 401 when DEV_AUTH_BYPASS=False.
        self.assertEqual(client.get("/protected").status_code, 401)
        # GET /api-keys/session reports unauthenticated and clears the stale cookie.
        r = client.get("/api-keys/session")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["authenticated"], False)
        self.assertIn("Max-Age=0", r.headers.get("set-cookie", ""))

        # Under DEV_AUTH_BYPASS=True, an invalid/stale cookie falls back to dev user.
        client.cookies.set(auth.API_SESSION_COOKIE, "tampered.secret")
        with mock.patch.object(auth, "DEV_AUTH_BYPASS", True):
            r = client.get("/protected")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["via"], "dev")

        # Precedence with Cloudflare Access: valid session cookie takes precedence (matching
        # GET /api-keys/session and prior Bearer precedence), while a stale cookie falls through
        # to Cloudflare Access without locking out the user.
        async def fake_access(_request):
            return "cf-user@example.com"

        with mock.patch.object(auth, "_access_identity", side_effect=fake_access):
            client.cookies.set(auth.API_SESSION_COOKIE, "tampered.secret")
            r = client.get("/protected")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json(), {"user_id": "cf-user@example.com", "via": "access"})

            client.cookies.set(auth.API_SESSION_COOKIE, self.secret)
            r = client.get("/protected")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json(), {"user_id": "alice@example.com", "via": "apikey"})

    async def test_revoking_api_key_invalidates_existing_session_cookie(self) -> None:
        client = TestClient(self.app)
        csrf = {"X-Requested-With": "XMLHttpRequest"}
        self.assertEqual(client.post("/api-keys/session", json={"api_key": self.secret}, headers=csrf).status_code, 200)
        self.assertEqual(client.get("/protected").status_code, 200)

        r = client.delete(f"/api-keys/{self.key_row.id}", headers=csrf)
        self.assertEqual(r.status_code, 200)
        self.assertIn("Max-Age=0", r.headers.get("set-cookie", ""))

        # Even if a captured copy of the revoked cookie is replayed, auth fails immediately.
        replay = TestClient(self.app)
        replay.cookies.set(auth.API_SESSION_COOKIE, self.secret)
        self.assertEqual(replay.get("/protected").status_code, 401)
        sess = replay.get("/api-keys/session")
        self.assertEqual(sess.json()["authenticated"], False)
        self.assertIn("Max-Age=0", sess.headers.get("set-cookie", ""))


if __name__ == "__main__":
    unittest.main()
