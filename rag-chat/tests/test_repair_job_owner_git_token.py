"""Issue #104: a repair job is readable only by its owner. Issue #105: git ops send the audit token."""

import logging
import unittest
from unittest.mock import patch

import httpx

from app.models.schemas import AuthContext
from app.repair.models import GitOpsConfig, RepairResult

real_async_client = httpx.AsyncClient
TOKEN = "audit-token-not-for-logs"


def _patch_http(handler):
    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(*args, **kwargs)

    return patch("httpx.AsyncClient", factory)


class JobOwnerTests(unittest.TestCase):
    def setUp(self) -> None:
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from app import auth
        from app.db import get_db
        from app.routers import repair as repair_router

        async def no_db():
            yield None

        self.app = FastAPI()
        self.app.include_router(repair_router.router)
        self.app.dependency_overrides[get_db] = no_db
        self.client = TestClient(self.app)
        for p in (patch.object(auth, "DEV_AUTH_BYPASS", False), patch.object(repair_router, "_jobs", {})):
            p.start()
            self.addCleanup(p.stop)
        job = RepairResult(job_id="repair-1", repo="r", status="completed", mode="review", created_at="t")
        self.assertTrue(repair_router._store_job(job, owner="alice"))

    def _as(self, user_id: str):
        from app.auth import require_user

        self.app.dependency_overrides[require_user] = lambda: AuthContext(user_id=user_id, via="apikey")
        return self.client.get("/api/repair/jobs/repair-1")

    def test_the_owner_reads_the_job_without_the_owner_field(self) -> None:
        r = self._as("alice")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["job_id"], "repair-1")
        self.assertNotIn("owner", r.json())

    def test_another_user_gets_a_404_like_a_missing_job(self) -> None:
        r = self._as("bob")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json(), self._as("bob").json())
        missing = self.client.get("/api/repair/jobs/repair-missing")
        self.assertEqual(r.json()["detail"].replace("repair-1", "X"), missing.json()["detail"].replace("repair-missing", "X"))

    def test_an_unauthenticated_caller_gets_a_401(self) -> None:
        self.assertEqual(self.client.get("/api/repair/jobs/repair-1").status_code, 401)

    def test_a_run_records_its_caller_as_owner(self) -> None:
        import asyncio

        from app.repair import multi_model
        from app.repair.models import RepairRequest
        from app.routers import repair as repair_router

        async def fake_generate(prompt: str, model: str, system: str) -> str:
            return ""

        async def scenario():
            with patch.object(multi_model, "_generate", fake_generate), \
                    patch.object(repair_router, "QDRANT_URL", ""), patch.object(repair_router, "AUDIT_API_URL", ""):
                resp = await repair_router.run_repair(
                    RepairRequest(repo="r", diff="--- a\n+++ b\n", validate_tests=False),
                    auth=AuthContext(user_id="carol", via="apikey"))
                it = resp.body_iterator
                first = await it.__anext__()
                await it.aclose()
                await asyncio.gather(*list(repair_router._tasks))
            import json
            return json.loads(first.split("data:", 1)[1])["job_id"]

        job_id = asyncio.run(scenario())
        self.assertEqual(repair_router._get_job(job_id)["owner"], "carol")


class GitOpsTokenTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, token: str):
        from app.routers import repair as repair_router

        seen: list[httpx.Request] = []

        def handler(req):
            seen.append(req)
            if req.url.path.endswith("/audit/git/branch"):
                return httpx.Response(200, json={"branch": "repair/abc"})
            if req.url.path.endswith("/audit/git/commit"):
                return httpx.Response(200, json={"sha": "abc123", "files_staged": 1})
            return httpx.Response(200, json={"pushed": True, "remote_url": "https://example/r"})

        cfg = GitOpsConfig(enabled=True, commit=True, push=True)
        with _patch_http(handler), patch.object(repair_router, "AUDIT_API_TOKEN", token), \
                patch.dict("os.environ", {"ARGUS_PLAIN_HTTP_KEY_HOSTS": "audit"}):
            result = await repair_router._run_git_ops(
                job_id="repair-abc", final_patch="patch", git_ops=cfg, repo="repo", audit_api_url="http://audit")
        return seen, result

    async def test_every_git_call_sends_the_audit_token(self) -> None:
        with self.assertLogs(level=logging.DEBUG) as logs:
            logging.getLogger("rag-chat.repair").info("start")
            seen, (branch, sha, push_url, err) = await self._run(TOKEN)
        self.assertEqual([r.url.path for r in seen], ["/audit/git/branch", "/audit/git/commit", "/audit/git/push"])
        self.assertTrue(all(r.headers.get("X-API-Token") == TOKEN for r in seen))
        self.assertEqual((branch, sha, err), ("repair/abc", "abc123", ""))
        self.assertNotIn(TOKEN, "\n".join(logs.output))

    async def test_no_token_makes_no_unauthenticated_call(self) -> None:
        seen, (branch, sha, push_url, err) = await self._run("")
        self.assertEqual(seen, [])
        self.assertIn("AI_AUDIT_API_TOKEN", err)


class GitOpsNeedTokenUpFrontTests(unittest.TestCase):
    def test_a_git_ops_run_without_the_token_is_a_422(self) -> None:
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from app.auth import require_user
        from app.db import get_db
        from app.routers import repair as repair_router

        async def no_db():
            yield None

        app = FastAPI()
        app.include_router(repair_router.router)
        app.dependency_overrides[get_db] = no_db
        app.dependency_overrides[require_user] = lambda: AuthContext(user_id="u", via="apikey")
        with patch.object(repair_router, "AUDIT_API_TOKEN", ""), \
                patch.object(repair_router, "AUDIT_API_URL", "http://audit"):
            r = TestClient(app).post("/api/repair/run", json={
                "repo": "r", "diff": "--- a\n+++ b\n", "git_ops": {"enabled": True}})
        self.assertEqual(r.status_code, 422)
        self.assertIn("AI_AUDIT_API_TOKEN", r.json()["detail"])


if __name__ == "__main__":
    unittest.main()
