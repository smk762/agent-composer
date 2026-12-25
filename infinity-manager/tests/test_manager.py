"""Infinity idle-manager proxy tests: a real aiohttp upstream, no Infinity child.

Run from infinity-manager/: python -m unittest discover -s tests -v
(needs fastapi, aiohttp and httpx; the image ships them with infinity_emb).
"""
import asyncio
import gzip
import os
import socket
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import httpx  # noqa: E402
import uvicorn  # noqa: E402
from aiohttp import web  # noqa: E402
from aiohttp.test_utils import TestServer  # noqa: E402
from yarl import URL  # noqa: E402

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
        self.assertIsNone(manager._upstream_url("%61dmin"))
        self.assertIsNone(manager._upstream_url("a/%2e%2e/admin"))
        self.assertEqual(manager._upstream_url("v1/embeddings").raw_path, "/v1/embeddings")

    async def _over_the_wire(self, targets: list[bytes]) -> dict[bytes, int]:
        """Status per request target, sent byte for byte over a socket to the manager under uvicorn."""
        listener = socket.create_server(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(manager.app, lifespan="off", log_level="error"))
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        statuses = {}
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if serving.done():
                        serving.result()  # raises what stopped it
                        self.fail("the test server stopped before it started")
                    await asyncio.sleep(0.01)
            for target in targets:
                reader, writer = await asyncio.open_connection(*listener.getsockname())
                writer.write(b"GET " + target + b" HTTP/1.1\r\nHost: manager\r\nConnection: close\r\n\r\n")
                await writer.drain()
                statuses[target] = int((await asyncio.wait_for(reader.read(), 10)).split()[1])
                writer.close()
        finally:
            server.should_exit = True
            await serving
        return statuses

    async def test_no_encoding_of_an_admin_path_reaches_the_upstream(self):
        # GET /admin/status is the manager's own route, so the plain spelling asks for another.
        # %2561 reaches the app as %61: each spelling goes out encoded once and encoded twice.
        marks = [b"%%%02x" % code for code in (*range(0x20), 0x7F)] + [b"%C2%85", b"%3f", b"%3F", b"%23", b"%5c", b"%5C"]
        once = [b"/%61dmin", b"/%41DMIN/status", b"/a/%2e%2e/admin", b"/%2E/aDmin", b"/%2fadmin", b"/admin%2Fother"]
        for mark in marks:
            once += [
                b"/" + mark + b"admin/status",
                b"/ad" + mark + b"min/status",
                b"/Admin" + mark + b"/status",
                b"/." + mark + b"/admin/status",
                b"/a/." + mark + b"./admin/status",
            ]
        targets = once + [target.replace(b"%", b"%25") for target in once]
        targets += [b"/admin", b"//admin/status", b"/./ADMIN", b"/a/../admin", b"/a\\..\\admin", b"/\\admin"]
        statuses = await self._over_the_wire(targets)
        self.assertEqual(self.upstream_seen, [])
        self.assertEqual({target: status for target, status in statuses.items() if status != 404}, {})

    async def _redirected(self, location: str, method: str = "GET") -> httpx.Response:
        """The manager's answer when the upstream answers 307 with *location*."""
        async def redirect(request: web.Request) -> web.Response:
            return web.Response(status=307, headers={"Location": location})

        app = web.Application()
        app.router.add_route("*", "/moved", redirect)
        app.router.add_route("*", "/{tail:.*}", self._record)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        manager.UPSTREAM = str(server.make_url("")).rstrip("/")
        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://manager") as client:
            return await client.request(method, "/moved")

    async def _record(self, request: web.Request) -> web.Response:
        self.upstream_seen.append(request.raw_path)
        return web.json_response({"reached": request.raw_path})

    async def test_an_upstream_redirect_goes_back_to_the_client_unfollowed(self):
        for method in ("GET", "POST"):
            for location in ("/admin/status", "/embeddings/"):
                with self.subTest(method=method, location=location):
                    resp = await self._redirected(location, method)
                    self.assertEqual((resp.status_code, resp.headers["location"]), (307, location))
        self.assertEqual(self.upstream_seen, [])

    async def test_a_redirect_to_the_childs_own_address_becomes_a_path_here(self):
        # A path the client then asks for is checked like any other: /admin/status is refused there.
        for path, wanted in (
            ("/embeddings/?a=1", "/embeddings/?a=1"),
            ("", "/"),
            ("?a=1", "/?a=1"),
            ("//elsewhere.example/x", "/elsewhere.example/x"),
            ("/\\elsewhere.example/x", "/elsewhere.example/x"),
        ):
            self.assertEqual(manager._client_location(manager.UPSTREAM + path), wanted)
        # Uppercase scheme and loopback alias (localhost) on the upstream port also rewrite to a local path.
        port = URL(manager.UPSTREAM).port
        self.assertEqual(manager._client_location(f"HTTP://LOCALHOST:{port}/embeddings/"), "/embeddings/")
        self.assertEqual(manager._client_location("next"), "next")

    async def test_non_upstream_and_protocol_relative_redirects_are_dropped(self):
        # pack-agent-composer-ec2fb9b431: non-upstream absolute URLs and protocol/backslash-relative
        # Locations must never pass through verbatim as open redirects.
        for bad in (
            "//evil.example/x",
            "/\\evil.example/x",
            "\\evil.example/x",
            "https://elsewhere.example/x",
            f"{manager.UPSTREAM}0/x",
            "javascript:alert(1)",
        ):
            with self.subTest(location=bad):
                self.assertIsNone(manager._client_location(bad))
                resp = await self._redirected(bad, "GET")
                self.assertEqual(resp.status_code, 307)
                self.assertNotIn("location", resp.headers)
        self.assertEqual(self.upstream_seen, [])

    async def test_ordinary_paths_arrive_as_they_were_sent(self):
        paths = [
            b"/", b"/models", b"/v1/embeddings", b"/docs/", b"/v1/models/nomic-ai/CodeRankEmbed",
            b"/administrator", b"/v1/admin", b"/a:b@c;d=e,f+g(h)!$&'*~", b"/a%20b", b"/caf%C3%A9", b"/v1/models?a=1&a=x%3Fy%23z",
        ]
        statuses = await self._over_the_wire(paths)
        self.assertEqual(statuses, {path: 200 for path in paths})
        self.assertEqual(self.upstream_seen[:-1], [path.decode() for path in paths[:-1]])
        sent = URL(self.upstream_seen[-1])
        self.assertEqual((sent.path, sent.query.getall("a")), ("/v1/models", ["1", "x?y#z"]))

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


class DefaultBindHostTests(unittest.TestCase):
    def test_listen_host_defaults_to_loopback(self):
        # pack-agent-composer-ef93de154a: unauthenticated manager proxy must default to 127.0.0.1,
        # not 0.0.0.0, unless INFINITY_MANAGER_HOST explicitly overrides it.
        import subprocess

        env = {k: v for k, v in os.environ.items() if k != "INFINITY_MANAGER_HOST"}
        mgr_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out = subprocess.check_output(
            [sys.executable, "-c", "import manager; print(manager.LISTEN_HOST)"],
            cwd=mgr_dir,
            env=env,
            text=True,
        ).strip()
        self.assertEqual(out, "127.0.0.1")


if __name__ == "__main__":
    unittest.main()
