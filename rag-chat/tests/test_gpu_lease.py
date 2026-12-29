"""argus-iris leases around Ollama calls (app/gpu_lease.py, #48).

rag-chat and rag-ingest carry identical copies of gpu_lease.py and of this test.
"""

import contextlib
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from argus_cortex.gpu import GpuLease, GpuLeaseRefused, GpuLeaseTimeout, NullCoordinator
from argus_cortex.gpu_broker import BrokerCoordinator, BrokerError
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import gpu_lease
from app.gpu_lease import GpuLeaseUnavailable, OllamaLeaseUnavailable, PriorityMiddleware, ollama_lease, service_lease
from app.inference_retry import run_with_oom_wait

LOCAL = "http://ollama:11434"

# Broker node names the tests resolve, so vet_node_url never touches real DNS.
_REAL_GETADDRINFO = socket.getaddrinfo
FAKE_DNS = {
    "jarrah": ["10.0.0.9"],
    "169.254.169.254.nip.io": ["169.254.169.254"],
    "mixed.example": ["10.0.0.7", "fd00:ec2::254"],
    "v6.example": ["fd12::9"],
}


def fake_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if host in FAKE_DNS:
        # Filtered by family like the real call, so a caller asking for one family gets only that one.
        entries = [(socket.AF_INET6 if ":" in a else socket.AF_INET, type or socket.SOCK_STREAM, proto or 6, "",
                    (a, port, 0, 0) if ":" in a else (a, port)) for a in FAKE_DNS[host]]
        return [e for e in entries if family in (socket.AF_UNSPEC, e[0])]
    try:
        # Literals only: never real DNS. Keep the caller's flags (asyncio passes all six positionally).
        return _REAL_GETADDRINFO(host, port, family, type, proto, flags | socket.AI_NUMERICHOST)
    except socket.gaierror:
        raise socket.gaierror(socket.EAI_NONAME, f"no such host {host!r}") from None



class FakeDnsTest(unittest.TestCase):
    def test_family_is_honoured(self):
        # pack-agent-composer-4a018a9caa: the fake returned both families whatever was asked.
        v4 = fake_getaddrinfo("mixed.example", 80, socket.AF_INET)
        self.assertEqual([e[4][0] for e in v4], ["10.0.0.7"])
        v6 = fake_getaddrinfo("mixed.example", 80, socket.AF_INET6)
        self.assertEqual([e[4][0] for e in v6], ["fd00:ec2::254"])
        self.assertEqual(len(fake_getaddrinfo("mixed.example", 80)), 2)


class _FakeCoordinator:
    """Records each lease request; grants *handle* or raises *error* on entry."""

    name = "broker"

    def __init__(self, handle=None, error=None):
        self.handle = handle or GpuLease(via="broker", lease_id="L1", node="dragon", base_url="http://dragon:11434")
        self.error = error
        self.requests = []
        self.exits = []

    @contextlib.asynccontextmanager
    async def alease(self, **kw):
        self.requests.append(kw)
        if self.error:
            raise self.error
        try:
            yield self.handle
        except BaseException as exc:
            self.exits.append(type(exc).__name__)
            raise
        else:
            self.exits.append(None)


class OllamaLeaseTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        for name, value in {
            "OLLAMA_URL": LOCAL,
            "HOME_NODE": "dragon",
            "NODE_URLS": {},
            "PINNED_MODELS": {"nomic-embed-text"},
        }.items():
            p = patch.object(gpu_lease, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(socket, "getaddrinfo", fake_getaddrinfo)
        p.start()
        self.addCleanup(p.stop)

    def _use(self, coordinator):
        p = patch.object(gpu_lease, "_coordinator", coordinator)
        p.start()
        self.addCleanup(p.stop)
        return coordinator

    async def test_no_broker_means_local_ollama_and_no_lease(self) -> None:
        self._use(NullCoordinator())
        async with ollama_lease("qwen3:8b", kind="chat", priority="interactive") as url:
            self.assertEqual(url, LOCAL)

    async def test_grant_on_the_home_node_keeps_the_local_url(self) -> None:
        coord = self._use(_FakeCoordinator())
        async with ollama_lease("qwen3:8b", kind="chat", priority="interactive") as url:
            self.assertEqual(url, LOCAL)
        req = coord.requests[0]
        self.assertEqual((req["target"], req["kind"], req["priority"]), ("ollama:qwen3:8b", "chat", "interactive"))
        self.assertIsNone(req["constraints"])
        self.assertFalse(req["preemptible"])
        # Whole footprint plus its weights, so iris reuses a loaded model (#50).
        self.assertEqual((req["min_vram_mb"], req["model_mb"]),
                         (gpu_lease.vram_mb("qwen3:8b"), gpu_lease.model_mb("qwen3:8b")))
        self.assertIsNotNone(req["model_mb"])
        self.assertEqual(coord.exits, [None])

    async def test_spill_uses_the_granted_node(self) -> None:
        spill = GpuLease(via="broker", lease_id="L2", node="jarrah", base_url="http://jarrah:11434/")
        self._use(_FakeCoordinator(spill))
        async with ollama_lease("qwen3:8b", kind="chat", priority="interactive") as url:
            self.assertEqual(url, "http://10.0.0.9:11434")  # pinned to the address it vetted
        with patch.object(gpu_lease, "NODE_URLS", {"jarrah": "http://192.168.200.109:11434"}):
            async with ollama_lease("qwen3:8b", kind="chat", priority="interactive") as url:
                self.assertEqual(url, "http://192.168.200.109:11434")

    async def test_unsafe_broker_url_is_refused_and_the_lease_released(self) -> None:
        for bad in ("http://169.254.169.254:80", "http://jarrah:11434/admin", "http://u:p@jarrah:11434"):
            coord = self._use(_FakeCoordinator(GpuLease(via="broker", lease_id="L3", node="jarrah", base_url=bad)))
            with self.assertRaises(OllamaLeaseUnavailable, msg=bad):
                async with ollama_lease("qwen3:8b", kind="chat", priority="interactive"):
                    self.fail("the body must not run against an unvetted node URL")
            self.assertEqual(coord.exits, ["GpuLeaseUnavailable"], bad)
        # OLLAMA_NODE_URLS is operator config and wins over the broker's URL
        self._use(_FakeCoordinator(GpuLease(via="broker", lease_id="L4", node="jarrah", base_url="http://169.254.169.254")))
        with patch.object(gpu_lease, "NODE_URLS", {"jarrah": "http://192.168.200.109:11434"}):
            async with ollama_lease("qwen3:8b", kind="chat", priority="interactive") as url:
                self.assertEqual(url, "http://192.168.200.109:11434")

    # pack-agent-composer-f5bc33e932
    async def test_metadata_addresses_outside_link_local_are_refused(self) -> None:
        for bad in ("http://[fd00:ec2::254]", "http://[fd00:ec2::254]:80", "http://[FD00:EC2:0::254]/",
                    "http://100.100.100.200", "http://100.100.100.200.:80", "http://1684301000",
                    "http://[::ffff:100.100.100.200]"):
            coord = self._use(_FakeCoordinator(GpuLease(via="broker", lease_id="L6", node="jarrah", base_url=bad)))
            with self.assertRaises(OllamaLeaseUnavailable, msg=bad):
                async with ollama_lease("qwen3:8b", kind="chat", priority="interactive"):
                    self.fail("the body must not run against a cloud metadata address")
            self.assertEqual(coord.exits, ["GpuLeaseUnavailable"], bad)
        # other unique-local and LAN nodes stay usable
        for ok in ("http://[fd00:ec2::253]:11434", "http://100.100.100.201:11434"):
            self._use(_FakeCoordinator(GpuLease(via="broker", lease_id="L7", node="jarrah", base_url=ok)))
            async with ollama_lease("qwen3:8b", kind="chat", priority="interactive") as url:
                self.assertEqual(url, ok)

    # pack-agent-composer-db49905b1f
    async def test_names_resolving_to_metadata_or_nowhere_are_refused(self) -> None:
        for bad in ("http://169.254.169.254.nip.io", "http://169.254.169.254.nip.io:11434",
                    "https://169.254.169.254.nip.io", "http://mixed.example:11434", "http://nowhere.example:11434"):
            coord = self._use(_FakeCoordinator(GpuLease(via="broker", lease_id="L8", node="jarrah", base_url=bad)))
            with self.assertRaises(OllamaLeaseUnavailable, msg=bad):
                async with ollama_lease("qwen3:8b", kind="chat", priority="interactive"):
                    self.fail("the body must not run against a name that resolves to cloud metadata")
            self.assertEqual(coord.exits, ["GpuLeaseUnavailable"], bad)

    # pack-agent-composer-db49905b1f
    async def test_http_node_names_are_pinned_to_the_vetted_address(self) -> None:
        # DNS rebinding: the name is benign when vetted and metadata afterwards. The call
        # must go to the address that was checked, not to whatever the name says next.
        answers = iter([["10.0.0.9"], ["169.254.169.254"]])

        def rebinding(host, port, *args, **kwargs):
            if host != "rebind.example":
                return fake_getaddrinfo(host, port, *args, **kwargs)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, port)) for a in next(answers)]

        self._use(_FakeCoordinator(GpuLease(via="broker", lease_id="L9", node="jarrah",
                                            base_url="http://rebind.example:11434")))
        with patch.object(socket, "getaddrinfo", rebinding):
            async with ollama_lease("qwen3:8b", kind="chat", priority="interactive") as url:
                self.assertEqual(url, "http://10.0.0.9:11434")
        for base, want in (("http://v6.example:11434/", "http://[fd12::9]:11434"),
                           ("http://jarrah", "http://10.0.0.9"),
                           ("https://jarrah:11434", "https://jarrah:11434")):  # TLS keeps the name
            self._use(_FakeCoordinator(GpuLease(via="broker", lease_id="L10", node="jarrah", base_url=base)))
            async with ollama_lease("qwen3:8b", kind="chat", priority="interactive") as url:
                self.assertEqual(url, want, base)

    async def test_other_node_without_a_url_is_refused_not_run_locally(self) -> None:
        coord = self._use(_FakeCoordinator(GpuLease(via="broker", lease_id="L5", node="jarrah", base_url="")))
        with self.assertRaisesRegex(OllamaLeaseUnavailable, "without a URL"):
            async with ollama_lease("qwen3:8b", kind="chat", priority="interactive"):
                self.fail("the body must not run on local Ollama for a lease on another node")
        self.assertEqual(coord.exits, ["GpuLeaseUnavailable"])

    async def test_fallback_handle_means_local(self) -> None:
        self._use(_FakeCoordinator(GpuLease(via="fallback")))
        async with ollama_lease("qwen3:8b", kind="chat", priority="interactive") as url:
            self.assertEqual(url, LOCAL)

    async def test_pinned_models_carry_the_home_node(self) -> None:
        coord = self._use(_FakeCoordinator())
        async with ollama_lease("nomic-embed-text", kind="embed-query", priority="interactive"):
            pass
        self.assertEqual(coord.requests[0]["constraints"].node, "dragon")

    async def test_header_priority_overrides_the_call_site(self) -> None:
        coord = self._use(_FakeCoordinator())
        token = gpu_lease._priority.set("batch")
        try:
            async with ollama_lease("qwen3:8b", kind="chat", priority="interactive"):
                pass
        finally:
            gpu_lease._priority.reset(token)
        self.assertEqual(coord.requests[0]["priority"], "batch")

    # pack-agent-composer-b13e15d22a
    async def test_header_priority_can_lower_but_never_raise_the_call_site(self) -> None:
        for asked, call_site, want in (("realtime", "batch", "batch"), ("interactive", "batch", "batch"),
                                       ("realtime", "interactive", "interactive"),
                                       ("background", "batch", "background"), (None, "batch", "batch")):
            coord = self._use(_FakeCoordinator())
            token = gpu_lease._priority.set(asked)
            try:
                async with ollama_lease("qwen3:8b", kind="repair", priority=call_site):
                    pass
            finally:
                gpu_lease._priority.reset(token)
            self.assertEqual(coord.requests[0]["priority"], want, (asked, call_site))

    # pack-agent-composer-f02051dcf7
    async def test_header_priority_counts_only_between_known_classes(self) -> None:
        for asked, call_site in (("realtime", "nightly"), ("background", "nightly"), ("urgent", "batch")):
            coord = self._use(_FakeCoordinator())
            token = gpu_lease._priority.set(asked)
            try:
                async with ollama_lease("qwen3:8b", kind="repair", priority=call_site):
                    pass
            finally:
                gpu_lease._priority.reset(token)
            self.assertEqual(coord.requests[0]["priority"], call_site, (asked, call_site))

    async def test_refusal_and_timeout_are_lease_errors_not_ooms(self) -> None:
        for error, retry_after in ((GpuLeaseRefused("can never fit"), None), (GpuLeaseTimeout("queued"), 30)):
            with self.subTest(error=type(error).__name__):
                self._use(_FakeCoordinator(error=error))
                with self.assertRaises(OllamaLeaseUnavailable) as caught:
                    async with ollama_lease("qwen3:8b", kind="chat", priority="interactive"):
                        self.fail("body must not run")
                self.assertEqual(caught.exception.retry_after, retry_after)
                self.assertNotIsInstance(caught.exception, RuntimeError)

    async def test_oom_loop_does_not_retry_a_lease_error(self) -> None:
        calls = []

        async def refused():
            calls.append(1)
            raise OllamaLeaseUnavailable("CUDA out of memory, says the broker")

        with self.assertRaises(OllamaLeaseUnavailable):
            await run_with_oom_wait(refused, max_wait_s=60, interval_s=1, on_oom=lambda: None)
        self.assertEqual(calls, [1])

    # pack-agent-composer-0c436a0e75, 2f48d9e9ba, 9c4f4e2d3a
    async def test_broker_auth_refusal_fails_closed(self) -> None:
        for code in (401, 403):
            with self.subTest(code=code):
                self._use(_FakeCoordinator(error=BrokerError(f"broker refused the request ({code}): bad token")))
                with self.assertLogs("gpu-lease", "ERROR"), self.assertRaises(OllamaLeaseUnavailable) as caught:
                    async with ollama_lease("qwen3:8b", kind="chat", priority="interactive"):
                        self.fail("a rejected token must not run the call unleased")
                self.assertEqual(caught.exception.retry_after, gpu_lease.LEASE_RETRY_AFTER_S)
                self.assertIn("credentials", caught.exception.detail)

    async def test_other_broker_4xx_falls_back_to_local_ollama(self) -> None:
        for error in (BrokerError("broker refused the request (404): no such route"),
                      BrokerError("broker refused the request (400): bad lease_version"),
                      BrokerError("broker sent an unreadable GpuLeaseResponse: 4011 is not a state")):
            with self.subTest(error=str(error)):
                self._use(_FakeCoordinator(error=error))
                with self.assertLogs("gpu-lease", "ERROR"):
                    async with ollama_lease("qwen3:8b", kind="chat", priority="interactive") as url:
                        self.assertEqual(url, LOCAL)

    async def test_against_cortex_broker_client_401_and_unreachable(self) -> None:
        """The real BrokerCoordinator: a 401 fails closed, an unreachable broker falls back."""
        self._allow_plain_http("morpheus:8120")

        def rejecting(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, json={"detail": "bad token"})

        def down(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        self._use(BrokerCoordinator("http://morpheus:8120", tenant="agent-composer", token="wrong",
                                    async_transport=httpx.MockTransport(rejecting)))
        with self.assertLogs("gpu-lease", "ERROR"), self.assertRaises(OllamaLeaseUnavailable):
            async with ollama_lease("qwen3:8b", kind="chat", priority="interactive"):
                self.fail("a 401 must not run the call unleased")
        self._use(BrokerCoordinator("http://morpheus:8120", tenant="agent-composer", token="t",
                                    async_transport=httpx.MockTransport(down)))
        async with ollama_lease("qwen3:8b", kind="chat", priority="interactive") as url:
            self.assertEqual(url, LOCAL)

    async def test_a_failure_resolving_the_url_releases_the_lease(self) -> None:
        coord = self._use(_FakeCoordinator())

        def broken(handle):
            raise KeyError(handle.node)

        with patch.object(gpu_lease, "url_for", broken):
            with self.assertRaises(KeyError):
                async with ollama_lease("qwen3:8b", kind="chat", priority="interactive"):
                    self.fail("body must not run")
        self.assertEqual(coord.exits, ["KeyError"])

    async def test_body_errors_propagate_and_release_the_lease(self) -> None:
        coord = self._use(_FakeCoordinator())
        with self.assertRaises(httpx.ConnectError):
            async with ollama_lease("qwen3:8b", kind="chat", priority="interactive"):
                raise httpx.ConnectError("down")
        self.assertEqual(coord.exits, ["ConnectError"])

    def _allow_plain_http(self, hosts: str) -> None:
        """ARGUS_PLAIN_HTTP_KEY_HOSTS: cortex >= 0.20 sends the broker token over plain http only to these."""
        p = patch.dict(os.environ, {"ARGUS_PLAIN_HTTP_KEY_HOSTS": hosts})
        p.start()
        self.addCleanup(p.stop)

    async def test_a_plain_http_broker_nobody_allowed_gets_no_token_and_falls_back(self) -> None:
        # cortex 0.20: the token isn't sent over plain http to a LAN host missing from
        # ARGUS_PLAIN_HTTP_KEY_HOSTS, and the broker then counts as unreachable. Calls go unleased.
        self._allow_plain_http("")
        seen = []

        def broker(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(401)

        with self.assertLogs("argus_cortex.gpu_broker", "WARNING") as logged:
            self._use(BrokerCoordinator("http://morpheus:8120", tenant="agent-composer", token="t",
                                        async_transport=httpx.MockTransport(broker)))
        self.assertIn("ARGUS_PLAIN_HTTP_KEY_HOSTS", "\n".join(logged.output))
        async with ollama_lease("qwen3:8b", kind="chat", priority="interactive") as url:
            self.assertEqual(url, LOCAL)
        self.assertFalse([r for r in seen if "authorization" in r.headers])

    async def test_against_cortex_broker_client(self) -> None:
        """The real BrokerCoordinator, with a mock broker that grants on jarrah."""
        self._allow_plain_http("morpheus:8120")
        seen = []

        def broker(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content or b"{}")
            seen.append((request.method, request.url.path, body))
            if request.url.path == "/leases":
                return httpx.Response(200, json={
                    "lease_version": "1.0", "lease_id": "abc", "state": "granted",
                    "node": "jarrah", "base_url": "http://jarrah:11434", "ttl_s": 60,
                })
            if request.url.path == "/leases/abc/release":
                return httpx.Response(200, json={"lease_version": "1.0", "lease_id": "abc", "state": "released"})
            return httpx.Response(404)

        self._use(BrokerCoordinator(
            "http://morpheus:8120", tenant="agent-composer", token="t",
            async_transport=httpx.MockTransport(broker),
        ))
        async with ollama_lease("qwen3:8b", kind="repair", priority="batch") as url:
            self.assertEqual(url, "http://10.0.0.9:11434")
        method, path, req = seen[0]
        self.assertEqual((method, path), ("POST", "/leases"))
        self.assertEqual((req["target"], req["kind"], req["priority"], req["tenant"]),
                         ("ollama:qwen3:8b", "repair", "batch", "agent-composer"))
        self.assertEqual((req["vram_mb"], req["model_mb"]),
                         (gpu_lease.vram_mb("qwen3:8b"), gpu_lease.model_mb("qwen3:8b")))
        self.assertEqual(seen[-1][1], "/leases/abc/release")
        self.assertEqual(seen[-1][2]["outcome"], "ok")


XTTS_HOME = "http://xtts:8031"


class ServiceLeaseTest(unittest.IsolatedAsyncioTestCase):
    """service_lease (#79): a lease on a service target such as xtts."""

    def setUp(self) -> None:
        p = patch.object(gpu_lease, "HOME_NODE", "dragon")
        p.start()
        self.addCleanup(p.stop)

    def _use(self, coordinator):
        p = patch.object(gpu_lease, "_coordinator", coordinator)
        p.start()
        self.addCleanup(p.stop)
        return coordinator

    def _lease(self, **kw):
        args = dict(kind="tts-synth", priority="interactive", home_url=XTTS_HOME, vram_mb=2000, model_mb=1800)
        args.update(kw)
        return service_lease("xtts", **args)

    async def test_no_broker_means_the_home_instance(self) -> None:
        self._use(NullCoordinator())
        async with self._lease() as url:
            self.assertEqual(url, XTTS_HOME)

    async def test_home_grant_ignores_the_gateway_base_url(self) -> None:
        # iris's base_url for dragon's xtts is rag-chat's resident gateway, which can't synthesise.
        gateway = GpuLease(via="broker", lease_id="X1", node="dragon",
                           base_url="http://192.168.1.198:9150/api/runtime/residents/xtts")
        coord = self._use(_FakeCoordinator(gateway))
        async with self._lease() as url:
            self.assertEqual(url, XTTS_HOME)
        req = coord.requests[0]
        self.assertEqual((req["target"], req["kind"], req["min_vram_mb"], req["model_mb"]),
                         ("xtts", "tts-synth", 2000, 1800))
        self.assertIsNone(req["constraints"])
        self.assertEqual(coord.exits, [None])

    async def test_other_node_uses_its_configured_url_else_the_vetted_base_url(self) -> None:
        grant = GpuLease(via="broker", lease_id="X2", node="morpheus", base_url="http://192.168.1.39:8141/")
        self._use(_FakeCoordinator(grant))
        async with self._lease() as url:
            self.assertEqual(url, "http://192.168.1.39:8141")
        async with self._lease(node_urls={"morpheus": "http://echo:8031"}) as url:
            self.assertEqual(url, "http://echo:8031")

    async def test_other_node_with_an_unusable_url_is_refused_and_released(self) -> None:
        grant = GpuLease(via="broker", lease_id="X3", node="morpheus", base_url="http://169.254.169.254")
        coord = self._use(_FakeCoordinator(grant))
        with self.assertRaises(GpuLeaseUnavailable):
            async with self._lease():
                self.fail("body ran")
        self.assertEqual(coord.exits, ["GpuLeaseUnavailable"])

    async def test_pin_home_constrains_the_node(self) -> None:
        coord = self._use(_FakeCoordinator())
        async with self._lease(pin_home=True):
            pass
        self.assertEqual(coord.requests[0]["constraints"].node, "dragon")

    async def test_pin_home_without_a_home_node_is_refused_not_relaxed(self) -> None:
        coord = self._use(_FakeCoordinator(GpuLease(via="broker", lease_id="X4", node="morpheus",
                                                    base_url="http://192.168.1.39:8141")))
        with patch.object(gpu_lease, "HOME_NODE", ""):
            with self.assertRaises(GpuLeaseUnavailable) as caught:
                async with self._lease(pin_home=True):
                    self.fail("body ran")
            self.assertIn("ARGUS_GPU_HOME_NODE", caught.exception.detail)
            self.assertEqual(coord.requests, [])
            # Without a broker a pinned call still goes to the home instance.
            self._use(NullCoordinator())
            async with self._lease(pin_home=True) as url:
                self.assertEqual(url, XTTS_HOME)

    async def test_refusal_and_timeout_raise_lease_errors(self) -> None:
        for error, retry in ((GpuLeaseRefused("never fits"), None), (GpuLeaseTimeout("queued"), 30)):
            self._use(_FakeCoordinator(error=error))
            with self.assertRaises(GpuLeaseUnavailable) as caught:
                async with self._lease():
                    self.fail("body ran")
            self.assertIn("tts-synth on xtts", caught.exception.detail)
            self.assertEqual(caught.exception.retry_after, retry)
            self.assertIs(OllamaLeaseUnavailable, GpuLeaseUnavailable)


class VramAndPinsTest(unittest.TestCase):
    def test_footprint_lookup(self) -> None:
        with patch.object(gpu_lease, "VRAM_MB", {"nomic-embed-text": 600, "qwen3": 5200, "qwen3:8b": 6000}), \
                patch.object(gpu_lease, "DEFAULT_VRAM_MB", 4000):
            self.assertEqual(gpu_lease.vram_mb("qwen3:8b"), 6000)
            self.assertEqual(gpu_lease.vram_mb("qwen3:4b"), 5200)
            self.assertEqual(gpu_lease.vram_mb("nomic-embed-text"), 600)
            self.assertEqual(gpu_lease.vram_mb("llama3.2:3b"), 4000)

    def test_model_lookup(self) -> None:
        with patch.object(gpu_lease, "VRAM_MB", {"sg": 6000, "small": 300}), \
                patch.object(gpu_lease, "MODEL_MB", {"sg": 3900, "qwen3:8b": 5300, "small": 500}), \
                patch.object(gpu_lease, "DEFAULT_VRAM_MB", 6000):
            self.assertEqual(gpu_lease.model_mb("sg:q4"), 3900)
            self.assertEqual(gpu_lease.model_mb("qwen3:8b"), 5300)
            self.assertIsNone(gpu_lease.model_mb("qwen3:4b"))
            self.assertEqual(gpu_lease.model_mb("small"), 300)  # never more than the footprint

    def test_defaults_declare_weights_for_the_known_models(self) -> None:
        for model, weights in {"nomic-embed-text": 320, "qwen3:8b": 5300}.items():
            self.assertEqual(gpu_lease._lookup(gpu_lease._DEFAULT_MODEL_MB, model), weights)

    def test_env_overrides_the_tables(self) -> None:
        with patch.dict("os.environ", {"OLLAMA_LEASE_MODEL_MB": "qwen3:8b=5000,bad=x"}):
            table = gpu_lease._mb_table("OLLAMA_LEASE_MODEL_MB", gpu_lease._DEFAULT_MODEL_MB)
        self.assertEqual(table["qwen3:8b"], 5000)
        self.assertEqual(table["nomic-embed-text"], 320)
        self.assertNotIn("bad", table)

    def test_pinned_defaults_follow_the_embed_model(self) -> None:
        env = {"EMBED_MODEL": "emb"}
        with patch.dict("os.environ", env, clear=False):
            import os

            os.environ.pop("OLLAMA_LEASE_PINNED_MODELS", None)
            self.assertEqual(gpu_lease._pinned_models(), {"emb"})
            with patch.dict("os.environ", {"OLLAMA_LEASE_PINNED_MODELS": ""}):
                self.assertEqual(gpu_lease._pinned_models(), {"emb"})
            with patch.dict("os.environ", {"OLLAMA_LEASE_PINNED_MODELS": "none"}):
                self.assertEqual(gpu_lease._pinned_models(), set())
            with patch.dict("os.environ", {"OLLAMA_LEASE_PINNED_MODELS": "a, b"}):
                self.assertEqual(gpu_lease._pinned_models(), {"a", "b"})

    def test_separators_alone_mean_the_default_not_no_pins(self) -> None:
        for raw in (",", " , ", ",,"):
            with self.subTest(raw=raw), patch.dict("os.environ", {"OLLAMA_LEASE_PINNED_MODELS": raw, "EMBED_MODEL": "emb"}):
                self.assertEqual(gpu_lease._pinned_models(), {"emb"})

    # pack-agent-composer-7d7b47cbc9
    def test_pinned_defaults_fallback_when_embed_model_is_empty(self) -> None:
        import os

        with patch.dict("os.environ", {}, clear=False):
            os.environ.pop("OLLAMA_LEASE_PINNED_MODELS", None)
            os.environ.pop("EMBED_MODEL", None)
            self.assertEqual(gpu_lease._pinned_models(), {"nomic-embed-text"})
            for empty in ("", "   "):
                with patch.dict("os.environ", {"EMBED_MODEL": empty}):
                    self.assertEqual(gpu_lease._pinned_models(), {"nomic-embed-text"})
                with patch.dict("os.environ", {"OLLAMA_LEASE_PINNED_MODELS": "", "EMBED_MODEL": empty}):
                    self.assertEqual(gpu_lease._pinned_models(), {"nomic-embed-text"})


class CoordinatorConfigTest(unittest.TestCase):
    def setUp(self) -> None:
        p = patch.object(gpu_lease, "_coordinator", None)
        p.start()
        self.addCleanup(p.stop)

    # pack-agent-composer-1a57e7deb1, ea24f61d3a
    def test_lease_timeout_must_be_finite_and_positive(self) -> None:
        for raw in ("nan", "inf", "-inf", "0", "-1", "soon"):
            env = {"ARGUS_GPU_COORDINATOR": "none", "ARGUS_GPU_LEASE_TIMEOUT_S": raw}
            with patch.dict("os.environ", env), \
                    self.assertRaisesRegex(ValueError, "ARGUS_GPU_LEASE_TIMEOUT_S", msg=raw):
                gpu_lease.coordinator()

    def test_the_suite_file_configures_the_broker(self) -> None:
        # #267: os.getenv ignored the file every other argus service reads.
        names = [n for n in os.environ if n.startswith("ARGUS_GPU_")]
        with tempfile.TemporaryDirectory() as tmp:
            suite = Path(tmp) / "suite.env"
            suite.write_text("ARGUS_GPU_COORDINATOR=broker\nARGUS_GPU_BROKER_URL=https://iris.example\n"
                             "ARGUS_GPU_BROKER_TOKEN=t0ken\n", encoding="utf-8")
            suite.chmod(0o600)
            with patch.dict("os.environ", {"ARGUS_ENV_FILE": str(suite)}), \
                    patch("argus_cortex.gpu.build_coordinator") as build:
                for name in names:
                    del os.environ[name]
                gpu_lease.coordinator()
        self.assertEqual(build.call_args.args, ("broker",))
        self.assertEqual(build.call_args.kwargs["broker_url"], "https://iris.example")
        self.assertEqual(build.call_args.kwargs["broker_token"], "t0ken")
        self.assertEqual(build.call_args.kwargs["fallback"], "none")  # cortex's own default is "lease"

    # pack-agent-composer-09293cc389, f1253d1eda
    def test_concurrent_first_calls_build_one_coordinator(self) -> None:
        import argus_cortex.gpu

        built = []

        def slow_build(*args, **kwargs):
            time.sleep(0.05)
            built.append(NullCoordinator())
            return built[-1]

        got, errors = [], []

        def call():
            try:
                got.append(gpu_lease.coordinator())
            except Exception as exc:  # a thread's exception would otherwise only be printed
                errors.append(exc)

        with patch.object(argus_cortex.gpu, "build_coordinator", slow_build), \
                patch.dict("os.environ", {"ARGUS_GPU_LEASE_TIMEOUT_S": ""}):
            threads = [threading.Thread(target=call) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(built), 1)
        self.assertEqual(len(got), 4)
        self.assertTrue(all(c is built[0] for c in got))


class FakeDnsTest(unittest.TestCase):
    # pack-agent-composer-243f0008d0, a5cc064850, 4dabff3248
    def test_fallback_accepts_the_full_signature_and_refuses_names(self) -> None:
        # asyncio's loop.getaddrinfo passes family, type, proto and flags positionally.
        infos = fake_getaddrinfo("127.0.0.1", 80, 0, socket.SOCK_STREAM, 0, socket.AI_PASSIVE)
        self.assertEqual(infos[0][4][0], "127.0.0.1")
        self.assertEqual(fake_getaddrinfo("10.0.0.1", 80, flags=socket.AI_ADDRCONFIG)[0][4][0], "10.0.0.1")
        with self.assertRaises(socket.gaierror):
            fake_getaddrinfo("nowhere.example", 80, 0, 0, 0, 0)


_REPO = Path(__file__).resolve().parents[2]


@unittest.skipUnless((_REPO / "rag-ingest" / "app").is_dir() and (_REPO / "rag-chat" / "app").is_dir(),
                     "needs the repo checkout with both services")
class SharedModulesTest(unittest.TestCase):
    def test_the_two_services_carry_identical_copies(self) -> None:
        for name in ("gpu_lease.py", "inference_retry.py", "metrics.py"):
            with self.subTest(module=name):
                self.assertEqual((_REPO / "rag-chat" / "app" / name).read_text(encoding="utf-8"),
                                 (_REPO / "rag-ingest" / "app" / name).read_text(encoding="utf-8"),
                                 f"rag-chat/app/{name} and rag-ingest/app/{name} must stay identical")


class PriorityMiddlewareTest(unittest.TestCase):
    def test_header_sets_the_priority_for_the_request(self) -> None:
        app = FastAPI()
        app.add_middleware(PriorityMiddleware)

        @app.get("/p")
        async def p():
            return {"priority": gpu_lease._priority.get()}

        client = TestClient(app)
        self.assertEqual(client.get("/p", headers={"X-Argus-Priority": "Batch"}).json(), {"priority": "batch"})
        self.assertEqual(client.get("/p", headers={"X-Argus-Priority": "urgent"}).json(), {"priority": None})
        self.assertEqual(client.get("/p").json(), {"priority": None})



if __name__ == "__main__":
    unittest.main()
