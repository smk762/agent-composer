"""validate_patch verdicts: whether the patch applied must be stated, and a patch that
didn't apply is never a pass, even when the server marks the run skipped. No network."""

import unittest
from unittest.mock import patch

import httpx

from app.repair import multi_model

real_async_client = httpx.AsyncClient
DIFF = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b"


def _patch_http(handler):
    def factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_async_client(*args, **kwargs)

    return patch("httpx.AsyncClient", factory)


# pack-agent-composer-67810e0699
class PatchAppliedTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, body):
        with _patch_http(lambda req: httpx.Response(200, json=body)):
            return await multi_model._validate_via_tests(DIFF, "repo", "http://audit")

    async def test_missing_or_non_bool_patch_applied_is_malformed(self) -> None:
        for applied in (None, "true", 1):
            body = {"passed": True, "failure_summary": []}
            if applied is not None:
                body["patch_applied"] = applied
            ok, errors = await self._run(body)
            self.assertIs(ok, False, applied)
            self.assertIn("malformed", errors[0])

    async def test_patch_that_did_not_apply_is_not_a_skipped_pass(self) -> None:
        # The audit API's own answer when git apply fails: skipped, with a skipped_reason.
        ok, errors = await self._run({
            "patch_applied": False, "patch_error": "corrupt patch at line 3", "passed": False,
            "skipped": True, "failure_summary": [], "skipped_reason": "patch did not apply",
        })
        self.assertIs(ok, False)
        self.assertIn("corrupt patch", errors[0])

    async def test_applied_and_skipped_still_passes(self) -> None:
        self.assertEqual(await self._run({"patch_applied": True, "skipped_reason": "no test runner"}), (True, []))


if __name__ == "__main__":
    unittest.main()
