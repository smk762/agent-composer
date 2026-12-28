"""Git ops stop before commit/push when the branch endpoint names no branch. No network, no model."""

import unittest
from unittest.mock import patch

import httpx

from app.repair.models import GitOpsConfig

real_async_client = httpx.AsyncClient
DIFF = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b"


def _patch_http(handler):
    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(*args, **kwargs)

    return patch("httpx.AsyncClient", factory)


# pack-agent-composer-b239656881
class GitOpsEmptyBranchTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_branch_stops_before_commit_and_push(self) -> None:
        from app.routers import repair as repair_router

        seen = []

        def handler(req):
            seen.append(req.url.path)
            if req.url.path.endswith("/audit/git/branch"):
                return httpx.Response(200, json={"branch": ""})
            return httpx.Response(200, json={"commit_sha": "abc", "push_url": "u"})

        cfg = GitOpsConfig(enabled=True, commit=True, push=True)
        with _patch_http(handler), patch.object(repair_router, "AUDIT_API_TOKEN", "t"), \
                patch.dict("os.environ", {"ARGUS_PLAIN_HTTP_KEY_HOSTS": "audit"}):
            branch, sha, push_url, err = await repair_router._run_git_ops(
                job_id="repair-abc", final_patch="patch", git_ops=cfg, repo="repo",
                audit_api_url="http://audit",
            )
        self.assertEqual(seen, ["/audit/git/branch"])
        self.assertEqual((branch, sha, push_url), ("", "", ""))
        self.assertIn("no branch", err)


# pack-agent-composer-b080ad4964
class GitOpsResponseShapeTests(unittest.IsolatedAsyncioTestCase):
    """Commit and push bodies that aren't the expected JSON object give a clear error, never a crash."""

    async def _run(self, commit_body, push_body=None):
        from app.routers import repair as repair_router

        seen = []

        def handler(req):
            seen.append(req.url.path)
            if req.url.path.endswith("/audit/git/branch"):
                return httpx.Response(200, json={"branch": "repair/abc"})
            if req.url.path.endswith("/audit/git/commit"):
                return httpx.Response(200, json=commit_body)
            return httpx.Response(200, json=push_body)

        cfg = GitOpsConfig(enabled=True, commit=True, push=True)
        with _patch_http(handler), patch.object(repair_router, "AUDIT_API_TOKEN", "t"), \
                patch.dict("os.environ", {"ARGUS_PLAIN_HTTP_KEY_HOSTS": "audit"}):
            result = await repair_router._run_git_ops(
                job_id="repair-abc", final_patch="patch", git_ops=cfg, repo="repo",
                audit_api_url="http://audit",
            )
        return seen, result

    async def test_non_object_commit_body_is_reported_and_push_skipped(self) -> None:
        seen, (branch, sha, push_url, err) = await self._run(["not", "a", "dict"])
        self.assertEqual(seen, ["/audit/git/branch", "/audit/git/commit"])
        self.assertEqual((branch, sha, push_url), ("repair/abc", "", ""))
        self.assertIn("commit response unreadable", err)

    async def test_null_sha_is_an_empty_string_not_a_crash(self) -> None:
        seen, (branch, sha, push_url, err) = await self._run({"sha": None, "files_staged": 1})
        self.assertEqual(sha, "")
        self.assertEqual(seen, ["/audit/git/branch", "/audit/git/commit"])
        self.assertIn("reported no commit", err)  # an empty error reads as success and resolves the pack

    async def test_a_skipped_commit_that_names_a_sha_is_not_pushed_or_reported(self) -> None:
        seen, (branch, sha, push_url, err) = await self._run({"skipped": True, "sha": "head123"}, {"pushed": True})
        self.assertEqual(seen, ["/audit/git/branch", "/audit/git/commit"])
        self.assertEqual((sha, push_url), ("", ""))
        self.assertIn("reported no commit", err)

    async def test_non_object_push_body_keeps_the_commit_sha(self) -> None:
        seen, (branch, sha, push_url, err) = await self._run({"sha": "abc123"}, ["pushed"])
        self.assertEqual((sha, push_url), ("abc123", ""))
        self.assertIn("push response unreadable", err)

    async def test_null_remote_url_is_an_empty_string(self) -> None:
        _, (branch, sha, push_url, err) = await self._run({"sha": "abc123"}, {"pushed": True, "remote_url": None})
        self.assertEqual((sha, push_url, err), ("abc123", "", ""))


if __name__ == "__main__":
    unittest.main()
