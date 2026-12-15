"""Admin auth fails closed: no ARGUS_ADMIN_TOKEN means 503; there is no opt-out."""
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import httpx  # noqa: E402

import manager  # noqa: E402


class AdminAuthTests(unittest.IsolatedAsyncioTestCase):
    async def _unload(self, env: dict, headers: dict | None = None) -> httpx.Response:
        clean = {k: v for k, v in os.environ.items() if k not in ("ARGUS_ADMIN_TOKEN", "ARGUS_ADMIN_OPEN")}
        with patch.dict(os.environ, {**clean, **env}, clear=True):
            transport = httpx.ASGITransport(app=manager.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://manager") as client:
                return await client.post("/admin/unload", headers=headers or {})

    async def test_unset_token_refuses_admin_posts(self):
        for env in ({}, {"ARGUS_ADMIN_TOKEN": ""}, {"ARGUS_ADMIN_TOKEN": "  "}):
            resp = await self._unload(env)
            self.assertEqual(resp.status_code, 503, env)
            self.assertIn("ARGUS_ADMIN_TOKEN", resp.json()["detail"])

    async def test_open_flag_does_not_open_admin(self):
        # A hand-written opt-out is the admin-fail-open defect: ARGUS_ADMIN_OPEN no longer opens anything.
        resp = await self._unload({"ARGUS_ADMIN_OPEN": "1"})
        self.assertEqual(resp.status_code, 503)

    async def test_token_set_needs_bearer(self):
        env = {"ARGUS_ADMIN_TOKEN": "s3cret", "ARGUS_ADMIN_OPEN": "1"}
        self.assertEqual((await self._unload(env)).status_code, 401)
        self.assertEqual((await self._unload(env, {"Authorization": "Bearer nope"})).status_code, 401)
        ok = await self._unload(env, {"Authorization": "Bearer s3cret"})
        self.assertEqual(ok.status_code, 200)


if __name__ == "__main__":
    unittest.main()
