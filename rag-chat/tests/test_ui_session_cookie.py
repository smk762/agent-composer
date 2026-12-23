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
                self.assertIn("X-Requested-With", html)
        self.assertNotIn('localStorage.getItem("rag_api_key")', index_html)
        self.assertNotIn("localStorage.getItem('rag_api_key')", index_html)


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

        async def override_db():
            async with self.Session() as session:
                yield session

        app.dependency_overrides[get_db] = override_db
        self.app = app
        self.bypass_patch = mock.patch.object(auth, "DEV_AUTH_BYPASS", False)
        self.bypass_patch.start()
        self.addCleanup(self.bypass_patch.stop)

    async def asyncTearDown(self) -> None:
        await self.engine.dispose()

    def test_session_cookie_lifecycle_and_httponly_attributes(self) -> None:
        client = TestClient(self.app)
        csrf = {"X-Requested-With": "XMLHttpRequest"}

        # Unauthenticated session status reports false.
        r = client.get("/api-keys/session")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"authenticated": False, "prefix": None, "user_id": None})

        # Invalid API key is refused.
        r = client.post("/api-keys/session", json={"api_key": "bad.key"}, headers=csrf)
        self.assertEqual(r.status_code, 401)

        # Valid API key sets an HttpOnly SameSite=Lax cookie (Secure under HTTPS).
        r = client.post(
            "/api-keys/session",
            json={"api_key": self.secret},
            headers={**csrf, "X-Forwarded-Proto": "https"},
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body, {"authenticated": True, "prefix": self.key_row.prefix, "user_id": "alice@example.com"})
        self.assertNotIn(self.secret, r.text)
        set_cookie = r.headers.get("set-cookie", "")
        self.assertIn("rag_api_session=", set_cookie)
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("samesite=lax", set_cookie.lower())
        self.assertIn("Secure", set_cookie)

        # Re-set over plain HTTP for TestClient's http://testserver cookie jar.
        r = client.post("/api-keys/session", json={"api_key": self.secret}, headers=csrf)
        self.assertEqual(r.status_code, 200)

        # Session status and protected GET/POST authenticate via the HttpOnly cookie.
        r = client.get("/api-keys/session")
        self.assertEqual(r.json()["authenticated"], True)
        self.assertNotIn(self.secret, r.text)

        r = client.get("/protected")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"user_id": "alice@example.com", "via": "apikey"})

        r = client.post("/protected", headers=csrf)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"user_id": "alice@example.com", "via": "apikey"})

        # Clearing the session logs out the browser.
        r = client.delete("/api-keys/session", headers=csrf)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["authenticated"], False)
        self.assertEqual(client.get("/protected").status_code, 401)

    def test_cookie_mutating_requests_enforce_csrf_and_bearer_callers_stay_unchanged(self) -> None:
        client = TestClient(self.app)
        csrf = {"X-Requested-With": "XMLHttpRequest"}
        self.assertEqual(client.post("/api-keys/session", json={"api_key": self.secret}, headers=csrf).status_code, 200)

        # Cookie POST without X-Requested-With is blocked (403).
        self.assertEqual(client.post("/protected").status_code, 403)

        # Cross-origin Origin header is blocked even with X-Requested-With (403).
        self.assertEqual(
            client.post("/protected", headers={**csrf, "Origin": "https://evil.example"}).status_code,
            403,
        )

        # Cross-site Sec-Fetch-Site is blocked (403).
        self.assertEqual(
            client.post("/protected", headers={**csrf, "Sec-Fetch-Site": "cross-site"}).status_code,
            403,
        )

        # Same-origin Origin + X-Requested-With succeeds.
        self.assertEqual(
            client.post("/protected", headers={**csrf, "Origin": "http://testserver"}).status_code,
            200,
        )

        # Non-browser Bearer API callers need no cookie or X-Requested-With header.
        bare = TestClient(self.app)
        r = bare.post("/protected", headers={"Authorization": f"Bearer {self.secret}"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"user_id": "alice@example.com", "via": "apikey"})

    async def test_revoking_api_key_invalidates_existing_session_cookie(self) -> None:
        client = TestClient(self.app)
        csrf = {"X-Requested-With": "XMLHttpRequest"}
        self.assertEqual(client.post("/api-keys/session", json={"api_key": self.secret}, headers=csrf).status_code, 200)
        self.assertEqual(client.get("/protected").status_code, 200)

        r = client.delete(f"/api-keys/{self.key_row.id}", headers=csrf)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(client.get("/protected").status_code, 401)
        self.assertEqual(client.get("/api-keys/session").json()["authenticated"], False)


if __name__ == "__main__":
    unittest.main()
