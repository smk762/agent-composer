"""Infinity idle-manager proxy tests: a real aiohttp upstream, no Infinity child.

Run from infinity-manager/: python -m unittest discover -s tests -v
(needs fastapi, aiohttp and httpx; the image ships them with infinity_emb).
"""
import asyncio
import gzip
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import httpx  # noqa: E402
from aiohttp import web  # noqa: E402
from aiohttp.test_utils import TestServer  # noqa: E402

import manager  # noqa: E402

PAYLOAD = b'{"data": [{"embedding": [0.1, 0.2, 0.3]}], "padding": "' + b"x" * 2048 + b'"}'


class ProxyEncodingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        async def embeddings(request: web.Request) -> web.Response:
            # Like any upstream honouring the client's Accept-Encoding: a gzip body.
            body = gzip.compress(PAYLOAD)
            return web.Response(
                body=body,
                headers={"Content-Encoding": "gzip", "Content-Type": "application/json"},
            )

        async def echo_query(request: web.Request) -> web.Response:
            return web.json_response({"a": request.query.getall("a", [])})

        upstream = web.Application()
        upstream.router.add_post("/embeddings", embeddings)
        upstream.router.add_get("/echo", echo_query)

        # Everything else the upstream receives is recorded and answered 200, so a request the
        # manager forwards shows up here whatever its spelling: a 404 alone can't tell "the
        # manager refused it" from "the upstream had no such route" (aiohttp doesn't merge
        # slashes, so a forwarded //admin/status would 404 upstream too).
        self.upstream_seen: list[str] = []

        async def upstream_catch_all(request: web.Request) -> web.Response:
            self.upstream_seen.append(request.raw_path)
            return web.json_response({"reached": request.raw_path})

        upstream.router.add_route("*", "/{tail:.*}", upstream_catch_all)
        self.server = TestServer(upstream)
        await self.server.start_server()

        self._saved = (manager.UPSTREAM, manager._ensure_started)
        manager.UPSTREAM = str(self.server.make_url("")).rstrip("/")

        async def _started() -> None:
            return None

        manager._ensure_started = _started

    async def asyncTearDown(self):
        manager.UPSTREAM, manager._ensure_started = self._saved
        await self.server.close()

    async def test_decompressed_body_is_not_labelled_gzip(self):
        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://manager") as client:
            resp = await client.post(
                "/embeddings", content=b"{}", headers={"Accept-Encoding": "gzip"}
            )
        self.assertEqual(resp.status_code, 200)
        self.assertNotIn("content-encoding", resp.headers)
        self.assertEqual(int(resp.headers["content-length"]), len(PAYLOAD))
        self.assertEqual(resp.content, PAYLOAD)

    async def test_repeated_query_params_are_all_forwarded(self):
        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://manager") as client:
            resp = await client.get("/echo?a=1&a=2")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"a": ["1", "2"]})

    async def _raw_get(self, raw_path: bytes) -> int:
        """Drive the ASGI app with a raw path, as a client that doesn't normalise URLs sends it."""
        sent = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        path = raw_path.decode()
        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET",
            "scheme": "http", "path": path, "raw_path": raw_path, "root_path": "",
            "query_string": b"", "headers": [], "client": ("127.0.0.1", 1), "server": ("manager", 80),
        }
        await manager.app(scope, receive, send)
        return next(m["status"] for m in sent if m["type"] == "http.response.start")

    async def test_upstream_admin_routes_are_not_proxied_in_any_spelling(self):
        spellings = (b"/admin", b"//admin/status", b"/./admin/status", b"/x/../admin/status", b"/admin/")
        statuses = {raw: await self._raw_get(raw) for raw in spellings}
        self.assertEqual(self.upstream_seen, [])
        self.assertEqual(statuses, {raw: 404 for raw in spellings})

    async def test_percent_encoded_admin_and_dot_segments_are_not_proxied(self):
        spellings = (
            b"/%61dmin",
            b"/%61dmin/status",
            b"/a/%2e%2e/admin",
            b"/a/%2e%2e/admin/status",
            b"/%2e/admin",
            b"/%2561dmin",
            b"/a/%252e%252e/admin",
            b"/Admin/status",
            b"/admin%2fstatus",
        )
        statuses = {raw: await self._raw_get(raw) for raw in spellings}
        self.assertEqual(self.upstream_seen, [])
        self.assertEqual(statuses, {raw: 404 for raw in spellings})
        self.assertIsNone(manager._upstream_path("%61dmin"))
        self.assertIsNone(manager._upstream_path("a/%2e%2e/admin"))
        self.assertEqual(manager._upstream_path("v1/embeddings"), "v1/embeddings")

    async def test_catch_all_upstream_records_forwarded_requests(self):
        # The check above is only as good as the recorder: a proxied path must land in it.
        self.assertEqual(await self._raw_get(b"/models"), 200)
        self.assertEqual(self.upstream_seen, ["/models"])

    async def test_a_body_over_the_cap_is_a_413_and_goes_nowhere(self):
        # pack-agent-composer-a50462810c: any size was read into memory and sent on.
        async def chunks():
            for _ in range(17):
                yield b"x" * (1024 * 1024)

        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://manager") as client:
            resp = await client.post("/models", content=chunks())  # no Content-Length
        self.assertEqual(resp.status_code, 413)
        self.assertEqual(self.upstream_seen, [])

    async def test_an_upstream_response_over_the_cap_is_a_502(self):
        with mock.patch.object(manager, "MAX_RESPONSE_BYTES", 64, create=True):
            transport = httpx.ASGITransport(app=manager.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://manager") as client:
                resp = await client.post("/embeddings", content=b"{}")
        self.assertEqual(resp.status_code, 502)

    # pack-agent-composer-da4bbd5604: upstream failures used to escape as bare 500s.
    async def _status_of(self, path: str) -> int:
        transport = httpx.ASGITransport(app=manager.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://manager") as client:
            return (await client.get(path)).status_code

    async def test_an_unreachable_or_crashing_child_is_a_502(self):
        async def drop(request: web.Request) -> web.Response:
            request.transport.close()  # the child dies mid-request
            return web.Response()

        app = web.Application()
        app.router.add_get("/drop", drop)
        server = TestServer(app)
        await server.start_server()
        manager.UPSTREAM = str(server.make_url("")).rstrip("/")
        try:
            self.assertEqual(await self._status_of("/drop"), 502)
        finally:
            await server.close()
        self.assertEqual(await self._status_of("/models"), 502)  # nothing listens there now
        self.assertEqual(manager._active_requests, 0)

    async def test_a_child_that_never_answers_is_a_504(self):
        async def hang(request: web.Request) -> web.Response:
            await asyncio.sleep(5)
            return web.Response()

        app = web.Application()
        app.router.add_get("/hang", hang)
        server = TestServer(app)
        await server.start_server()
        saved, manager.REQUEST_TIMEOUT_S = manager.REQUEST_TIMEOUT_S, 0.2
        manager.UPSTREAM = str(server.make_url("")).rstrip("/")
        try:
            self.assertEqual(await self._status_of("/hang"), 504)
        finally:
            manager.REQUEST_TIMEOUT_S = saved
            await server.close()
        self.assertEqual(manager._active_requests, 0)


if __name__ == "__main__":
    unittest.main()
