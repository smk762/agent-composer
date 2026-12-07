"""ComfyUI prompts we give up on are removed from the shared queue."""

import asyncio
import unittest
from unittest import mock

from app.providers import comfyui


class _Resp:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass


class _Client:
    calls: list = []
    running: list = []

    def __init__(self, *a, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url, **kw):
        _Client.calls.append(("GET", url, None))
        if url.endswith("/queue"):
            return _Resp(payload={"queue_running": _Client.running, "queue_pending": []})
        return _Resp(status_code=404)

    async def post(self, url, json=None, **kw):
        _Client.calls.append(("POST", url, json))
        if url.endswith("/prompt"):
            return _Resp(payload={"prompt_id": "p1"})
        return _Resp()


class ComfyUICancelTests(unittest.TestCase):
    def setUp(self):
        _Client.calls = []
        _Client.running = []
        patches = [
            mock.patch.object(comfyui.httpx, "AsyncClient", _Client),
            mock.patch.object(comfyui, "_POLL_INTERVAL", 0),
            mock.patch.object(comfyui, "_MAX_POLLS", 2),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.provider = comfyui.ComfyUIProvider()

    def _posts(self):
        return [(url.rsplit("/", 1)[-1], body) for method, url, body in _Client.calls if method == "POST"]

    def test_timed_out_pending_prompt_is_deleted_from_the_queue(self):
        with self.assertRaises(TimeoutError):
            asyncio.run(self.provider.generate_image("a cat"))
        posts = self._posts()
        self.assertIn(("queue", {"delete": ["p1"]}), posts)
        self.assertNotIn("interrupt", [name for name, _ in posts])

    def test_timed_out_running_prompt_is_interrupted(self):
        _Client.running = [[0, "p1", {}, {}, []]]
        with self.assertRaises(TimeoutError):
            asyncio.run(self.provider.generate_image("a cat"))
        posts = self._posts()
        self.assertIn(("interrupt", {"prompt_id": "p1"}), posts)
        self.assertIn(("queue", {"delete": ["p1"]}), posts)

    def test_cancelled_request_cancels_the_prompt(self):
        async def run():
            task = asyncio.create_task(self.provider.generate_image("a cat"))
            await asyncio.sleep(0.01)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        with mock.patch.object(comfyui, "_POLL_INTERVAL", 10):
            asyncio.run(run())
        self.assertIn(("queue", {"delete": ["p1"]}), self._posts())

    def test_network_error_while_polling_cancels_the_prompt(self):
        real_get = _Client.get

        async def flaky_get(self, url, **kw):
            if "/history/" in url:
                raise comfyui.httpx.ConnectError("blip")
            return await real_get(self, url, **kw)

        with mock.patch.object(_Client, "get", flaky_get):
            with self.assertRaises(comfyui.httpx.ConnectError):
                asyncio.run(self.provider.generate_image("a cat"))
        self.assertIn(("queue", {"delete": ["p1"]}), self._posts())

    # pack-agent-composer-fb976abcfe
    def test_queue_timeout_after_acceptance_cancels_the_prompt(self):
        """ComfyUI may have queued the prompt even though its /prompt response never arrived."""
        real_post = _Client.post

        async def lost_response_post(self, url, json=None, **kw):
            if url.endswith("/prompt"):
                _Client.calls.append(("POST", url, json))
                raise comfyui.httpx.ReadTimeout("accepted, response lost")
            return await real_post(self, url, json=json, **kw)

        with mock.patch.object(_Client, "post", lost_response_post):
            with self.assertRaises(comfyui.httpx.ReadTimeout):
                asyncio.run(self.provider.generate_image("a cat"))
        posts = self._posts()
        sent_id = next(body for name, body in posts if name == "prompt").get("prompt_id")
        self.assertTrue(sent_id)
        self.assertIn(("queue", {"delete": [sent_id]}), posts)

    def test_failed_workflow_is_not_cancelled(self):
        async def error_get(self, url, **kw):
            _Client.calls.append(("GET", url, None))
            return _Resp(payload={"p1": {"status": {"status_str": "error"}}})

        with mock.patch.object(_Client, "get", error_get):
            with self.assertRaises(RuntimeError):
                asyncio.run(self.provider.generate_image("a cat"))
        self.assertNotIn(("queue", {"delete": ["p1"]}), self._posts())

    # pack-agent-composer-134ff3614e
    def test_completed_prompt_without_images_is_a_failure(self):
        async def empty_get(self, url, **kw):
            _Client.calls.append(("GET", url, None))
            return _Resp(payload={"p1": {"status": {"completed": True}, "outputs": {}}})

        with mock.patch.object(_Client, "get", empty_get):
            with self.assertRaises(RuntimeError):
                asyncio.run(self.provider.generate_image("a cat"))


if __name__ == "__main__":
    unittest.main()
