"""/admin/* auth fails closed: no ARGUS_ADMIN_TOKEN means 503, with no hand-written opt-out.

Run from modernbert/: python -m pytest tests/test_admin_auth.py -v
"""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))

from test_modernbert_packs import _import_main  # noqa: E402  (stubs torch when absent)


class AdminAuthTests(unittest.IsolatedAsyncioTestCase):
    async def _request(self, method: str, path: str, env: dict, headers: dict | None = None, json=None):
        import httpx

        main = _import_main()
        clean = {k: v for k, v in os.environ.items() if k not in ("ARGUS_ADMIN_TOKEN", "ARGUS_ADMIN_OPEN")}
        with mock.patch.dict(os.environ, {**clean, **env}, clear=True):
            transport = httpx.ASGITransport(app=main.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://mb") as client:
                return await client.request(method, path, headers=headers or {}, json=json)

    async def _post(self, path: str, env: dict, headers: dict | None = None):
        return await self._request("POST", path, env, headers=headers)

    async def _put(self, path: str, env: dict, json=None, headers: dict | None = None):
        return await self._request("PUT", path, env, headers=headers, json=json)

    async def test_unset_token_refuses_admin_posts(self):
        for env in ({}, {"ARGUS_ADMIN_TOKEN": ""}, {"ARGUS_ADMIN_TOKEN": "  "}):
            resp = await self._post("/admin/unload", env)
            self.assertEqual(resp.status_code, 503, env)
            self.assertIn("ARGUS_ADMIN_TOKEN", resp.json()["detail"])

    async def test_admin_open_does_not_bypass_an_unset_token(self):
        # ARGUS_ADMIN_OPEN was a hand-written dev opt-out (suite rule admin-fail-open):
        # with no token every admin and lifecycle POST stays closed, whatever it says.
        for path in ("/admin/unload", "/admin/evict", "/admin/wake", "/model/unload"):
            resp = await self._post(path, {"ARGUS_ADMIN_OPEN": "1"})
            self.assertEqual(resp.status_code, 503, path)

    async def test_token_set_needs_bearer(self):
        env = {"ARGUS_ADMIN_TOKEN": "s3cret", "ARGUS_ADMIN_OPEN": "1"}
        self.assertEqual((await self._post("/admin/unload", env)).status_code, 401)
        ok = await self._post("/admin/unload", env, {"Authorization": "Bearer s3cret"})
        self.assertEqual(ok.status_code, 200)

    async def test_model_lifecycle_routes_need_the_admin_token(self):
        # rag-chat's pipeline proxy checks its user, but the sidecar can't rely on that:
        # a direct POST to /model/{load,evict,unload} gets the same gate as /admin/*.
        env = {"ARGUS_ADMIN_TOKEN": "s3cret"}
        for path in ("/model/load", "/model/evict", "/model/unload"):
            self.assertEqual((await self._post(path, {})).status_code, 503, path)
            self.assertEqual((await self._post(path, env)).status_code, 401, path)
        ok = await self._post("/model/unload", env, {"Authorization": "Bearer s3cret"})
        self.assertEqual(ok.status_code, 200)

    async def test_put_labels_needs_the_admin_token(self):
        main = _import_main()
        payload = {"labels": ["joy", "sad"]}
        self.assertEqual((await self._put("/labels", {}, json=payload)).status_code, 503)
        env = {"ARGUS_ADMIN_TOKEN": "s3cret"}
        self.assertEqual((await self._put("/labels", env, json=payload)).status_code, 401)
        self.assertEqual(
            (await self._put("/labels", env, json=payload, headers={"Authorization": "Bearer wrong"})).status_code,
            401,
        )
        with mock.patch.object(main.classifier, "update_labels", new=mock.AsyncMock()):
            ok = await self._put("/labels", env, json=payload, headers={"Authorization": "Bearer s3cret"})
        self.assertEqual(ok.status_code, 200)


if __name__ == "__main__":
    unittest.main()
