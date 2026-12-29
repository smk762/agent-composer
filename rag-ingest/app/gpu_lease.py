"""argus-iris GPU leases around Ollama calls (#48).

``async with ollama_lease(model, kind=..., priority=...) as base_url:`` holds an
``ollama:<model>`` lease from the suite's GPU broker for its body and yields the Ollama
base URL to call: the local ``OLLAMA_URL`` unless the broker placed the work on another
node (spilling to jarrah), then that node's URL. :func:`service_lease` does the same for a
service target such as ``xtts`` (#79), yielding the URL of the instance the broker chose.

Off by default. ``ARGUS_GPU_COORDINATOR=broker`` turns it on, with argus-cortex's other
``ARGUS_GPU_*`` variables (``BROKER_URL``, ``BROKER_TOKEN``, ``TENANT``,
``TENANT_MANIFEST``, ``LEASE_TIMEOUT_S``). Here ``ARGUS_GPU_BROKER_FALLBACK`` defaults
to ``none``, not cortex's ``lease``: a host flock would serialise every Ollama call.

* **Fails open only when the broker can't decide.** An unreachable broker (or a 5xx) is
  cortex's fallback (``none``: no gating, local Ollama). A broker that answers with another
  4xx (404, an incompatible version, an unreadable payload) is logged and the call goes to
  local Ollama too. A **401 or 403** fails closed: :class:`GpuLeaseUnavailable` (a 503),
  because a bad token or revoked tenant must not quietly bypass GPU arbitration.
* **Refusals are not OOMs.** A refused or timed-out lease raises
  :class:`GpuLeaseUnavailable` (alias ``OllamaLeaseUnavailable``), which is not a ``RuntimeError``, and the lease is taken
  outside ``run_with_oom_wait``, so the OOM loop never polls on it. Routes answer 503
  with ``Retry-After``.
* **Pinned models** (``OLLAMA_LEASE_PINNED_MODELS``) carry a node constraint
  (``ARGUS_GPU_HOME_NODE``). By default that is the text embedder, which must match the
  vectors ingest wrote; anything else may spill.
* **Footprint**: ``min_vram_mb`` is the whole footprint (``OLLAMA_LEASE_VRAM_MB``) and
  ``model_mb`` its weights (``OLLAMA_LEASE_MODEL_MB``), so iris asks only for the working
  set when the model is already loaded. ``gpu-tenant.yaml``'s kinds carry the same figures.
* **Priority**: each call site passes its class; a request's ``X-Argus-Priority`` header
  (:class:`PriorityMiddleware`) can lower it, never raise it, so a caller can yield to
  other work but can't jump the broker's queue (:func:`_effective_priority`).

rag-chat and rag-ingest each carry a copy of this module (like ``inference_retry.py``);
keep them identical.
"""

from __future__ import annotations

import contextlib
import contextvars
import ipaddress
import logging
import math
import os
import re
import socket
import threading
from typing import AsyncIterator, Optional
from urllib.parse import urlsplit

from argus_cortex import settings

log = logging.getLogger("gpu-lease")

PRIORITIES = ("realtime", "interactive", "batch", "background")
LEASE_RETRY_AFTER_S = 30

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434").rstrip("/")
HOME_NODE = settings.get("ARGUS_GPU_HOME_NODE", "")
DEFAULT_VRAM_MB = 6000


def _pairs(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in raw.split(","):
        key, sep, value = item.strip().partition("=")
        if sep and key.strip() and value.strip():
            out[key.strip()] = value.strip()
    return out


def _mb_table(env: str, defaults: dict[str, int]) -> dict[str, int]:
    """*defaults* overridden by ``model=MiB,…`` pairs from *env*."""
    table = dict(defaults)
    for model, mb in _pairs(os.getenv(env, "")).items():
        try:
            table[model] = max(0, int(mb))
        except ValueError:
            log.warning("%s: ignoring %s=%r", env, model, mb)
    return table


# Whole footprint per model: weights plus working set (KV cache, activations).
_DEFAULT_VRAM_MB = {"nomic-embed-text": 600}
# The part of it that is weights and stays loaded after the call (#50): Ollama /api/ps
# size_vram at the context each call site sends (2026-11-16). iris counts a lease as
# working + model and skips the model part when the model is already resident, so a
# call against a loaded model asks only for its working set. A larger num_ctx grows
# the KV cache, which is working set: raise OLLAMA_LEASE_VRAM_MB, not this.
_DEFAULT_MODEL_MB = {"nomic-embed-text": 320, "qwen3:8b": 5300}


# "<node>=http://<HOST>:11434": the URL to call on a node, when the broker's
# base_url for it doesn't resolve from inside the container.
NODE_URLS = {node: url.rstrip("/") for node, url in _pairs(os.getenv("OLLAMA_NODE_URLS", "")).items()}
VRAM_MB = _mb_table("OLLAMA_LEASE_VRAM_MB", _DEFAULT_VRAM_MB)
MODEL_MB = _mb_table("OLLAMA_LEASE_MODEL_MB", _DEFAULT_MODEL_MB)
try:
    DEFAULT_VRAM_MB = max(0, int(os.getenv("OLLAMA_LEASE_DEFAULT_VRAM_MB", str(DEFAULT_VRAM_MB))))
except ValueError:
    pass



def _pinned_models() -> set[str]:
    """``OLLAMA_LEASE_PINNED_MODELS``; unset or empty means the text-embed model, ``none`` none."""
    raw = os.getenv("OLLAMA_LEASE_PINNED_MODELS", "").strip()
    if raw.lower() == "none":
        return set()
    models = {m.strip() for m in raw.split(",") if m.strip()}
    # Empty, or only separators (","): the default, never "pin nothing" (that is "none").
    return models or {os.getenv("EMBED_MODEL", "").strip() or "nomic-embed-text"}


PINNED_MODELS = _pinned_models()

_priority: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("argus_priority", default=None)


class GpuLeaseUnavailable(Exception):
    """The broker refused the lease, or didn't grant it in time. Not an OOM: don't retry it as one."""

    def __init__(self, detail: str, *, retry_after: int | None = LEASE_RETRY_AFTER_S) -> None:
        super().__init__(detail)
        self.detail = detail
        self.retry_after = retry_after


# The name the Ollama call sites (and main.py's 503 handler) use.
OllamaLeaseUnavailable = GpuLeaseUnavailable


class PriorityMiddleware:
    """Puts a valid ``X-Argus-Priority`` header in a context variable for the request's leases."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        value = None
        for name, raw in scope.get("headers", []):
            if name == b"x-argus-priority":
                value = raw.decode("latin-1").strip().lower()
                break
        token = _priority.set(value if value in PRIORITIES else None)
        try:
            await self.app(scope, receive, send)
        finally:
            _priority.reset(token)


def _effective_priority(call_site: str) -> str:
    """The call site's class, or the request's ``X-Argus-Priority`` when that is lower."""
    asked = _priority.get()
    if asked not in PRIORITIES or call_site not in PRIORITIES:
        return call_site
    if PRIORITIES.index(asked) > PRIORITIES.index(call_site):
        return asked
    return call_site


def _lease_timeout() -> float | None:
    """``ARGUS_GPU_LEASE_TIMEOUT_S``: unset means cortex's default; anything but a finite
    positive number is a configuration error (``nan`` would never time out)."""
    raw = settings.get("ARGUS_GPU_LEASE_TIMEOUT_S")
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"ARGUS_GPU_LEASE_TIMEOUT_S must be a finite number of seconds above 0, not {raw!r}")
    return value


_coordinator = None
_coordinator_lock = threading.Lock()


def coordinator():
    """The process's coordinator, built once from the environment, else the Argus suite file (``none`` when unset).

    Not ``argus_cortex.gpu.coordinator_from_env``: a broker URL alone would turn leases on there, and its fallback is
    ``lease``."""
    global _coordinator
    if _coordinator is not None:
        return _coordinator
    with _coordinator_lock:
        if _coordinator is not None:
            return _coordinator
        from argus_cortex.gpu import build_coordinator

        built = build_coordinator(
            settings.get("ARGUS_GPU_COORDINATOR", "none"),
            timeout_s=_lease_timeout(),
            broker_url=settings.get("ARGUS_GPU_BROKER_URL"),
            broker_token=settings.get("ARGUS_GPU_BROKER_TOKEN"),
            tenant=settings.get("ARGUS_GPU_TENANT"),
            manifest_path=settings.get("ARGUS_GPU_TENANT_MANIFEST"),
            fallback=settings.get("ARGUS_GPU_BROKER_FALLBACK", "none"),
        )
        if built.name == "broker" and PINNED_MODELS and not HOME_NODE:
            log.warning("ARGUS_GPU_HOME_NODE is unset: pinned models %s may be placed on any node",
                        sorted(PINNED_MODELS))
        log.info("GPU leases for Ollama: %s coordinator", built.name)
        _coordinator = built
    return _coordinator


# BrokerError carries the status only in its message ("broker refused the request (401): …").
_AUTH_REFUSAL = re.compile(r"\brefused the request \((401|403)\)")


def _auth_refusal(exc: Exception) -> bool:
    """Did the broker refuse our credentials (401/403), rather than fail some other way?"""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in (401, 403)
    return bool(_AUTH_REFUSAL.search(str(exc)))


def _lookup(table: dict[str, int], model: str) -> int | None:
    """Exact model name, then the name without its tag."""
    if model in table:
        return table[model]
    return table.get(model.rsplit(":", 1)[0])


def vram_mb(model: str) -> int:
    """Declared footprint: exact model name, then the name without its tag, then the default."""
    mb = _lookup(VRAM_MB, model)
    return DEFAULT_VRAM_MB if mb is None else mb


def model_mb(model: str) -> int | None:
    """The weights part of :func:`vram_mb` (never more than it); ``None`` when unknown,
    which the broker reads as "all of it is working set"."""
    mb = _lookup(MODEL_MB, model)
    return None if mb is None else min(mb, vram_mb(model))


def _metadata_host(host: str) -> bool:
    """Is ``host`` a cloud metadata address literal, in any form the socket layer accepts:
    decimal or hex IPv4, a trailing dot, IPv4 inside IPv6.

    That is any link-local address (169.254.169.254, fe80::/10) plus the metadata
    endpoints that are not link-local (:data:`_METADATA_ADDRESSES`), such as AWS's IPv6
    IMDS ``fd00:ec2::254``, a unique-local address."""
    host = host.strip().rstrip(".").strip("[]").split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        try:
            ip = ipaddress.IPv4Address(socket.inet_aton(host))
        except (OSError, ValueError):
            return False
    inner = None
    if isinstance(ip, ipaddress.IPv6Address):
        packed = int(ip)
        inner = ip.ipv4_mapped or ip.sixtofour or (
            ipaddress.IPv4Address(packed & 0xFFFFFFFF)
            if ip in _NAT64 or (packed >> 32 == 0 and packed > 0xFFFF) else None)
    return any(a is not None and (a.is_link_local or a in _METADATA_ADDRESSES) for a in (ip, inner))


# Cloud metadata endpoints outside the link-local ranges.
_METADATA_ADDRESSES = frozenset(ipaddress.ip_address(a) for a in (
    "fd00:ec2::254",    # AWS IMDS over IPv6 (Nitro)
    "100.100.100.200",  # Alibaba Cloud metadata
))


_NAT64 = ipaddress.ip_network("64:ff9b::/96")


def vet_node_url(url: str) -> str:
    """A broker-supplied node URL, normalised, or :class:`OllamaLeaseUnavailable`.

    The broker names the node and its base URL, and every Ollama call of the lease goes
    there. It is accepted only as a bare ``http(s)://host[:port]`` origin (no credentials,
    path, query or fragment) whose host is not a metadata address (:func:`_metadata_host`),
    so a compromised or misconfigured broker can't point the service at cloud metadata or
    smuggle a path into the call.

    A host name is resolved here and refused if it doesn't resolve or any address is a
    metadata address, so a name like ``169.254.169.254.nip.io`` can't get past the literal
    check. An ``http`` URL comes back with the host replaced by the vetted address, so the
    calls connect where the check looked and a DNS rebind between check and connect can't
    reach metadata. ``https`` keeps the name (its certificate is for the name); metadata
    endpoints speak plain HTTP, so a rebound TLS connection to them fails the handshake.
    ``OLLAMA_NODE_URLS`` (operator config) is not vetted: it is used as written.
    """
    try:
        parts = urlsplit((url or "").strip())
        parts.port  # noqa: B018 — raises ValueError on a bad port
    except ValueError:
        parts = None
    if (parts is None or parts.scheme not in ("http", "https") or not parts.hostname
            or parts.username is not None or parts.password is not None
            or parts.path not in ("", "/") or parts.query or parts.fragment):
        raise GpuLeaseUnavailable(f"GPU broker gave an unusable node URL {url!r}: expected http(s)://host[:port]")
    if _metadata_host(parts.hostname):
        raise GpuLeaseUnavailable(f"GPU broker gave a cloud metadata node URL {url!r}, which is never allowed")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        addrs = [info[4][0] for info in socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)]
    except (OSError, UnicodeError) as exc:
        raise GpuLeaseUnavailable(f"GPU broker gave a node URL {url!r} whose host doesn't resolve: {exc}") from exc
    if not addrs:
        raise GpuLeaseUnavailable(f"GPU broker gave a node URL {url!r} whose host doesn't resolve")
    if any(_metadata_host(a) for a in addrs):
        raise GpuLeaseUnavailable(f"GPU broker gave a node URL {url!r} that resolves to a cloud metadata address")
    if parts.scheme == "https":
        return f"https://{parts.netloc}"
    # Pin http to the address just vetted (zone id dropped: link-local is refused anyway).
    ip = ipaddress.ip_address(addrs[0].split("%", 1)[0])
    host = f"[{ip}]" if ip.version == 6 else str(ip)
    return f"http://{host}:{port}" if parts.port else f"http://{host}"


def url_for(handle, home_url: str | None = None, node_urls: dict[str, str] | None = None,
            node_urls_env: str = "OLLAMA_NODE_URLS") -> str:
    """Where to send the call: the local service unless the broker placed it on another node.

    *home_url* is the local service (default ``OLLAMA_URL``) and *node_urls* the operator's
    per-node URLs (default ``OLLAMA_NODE_URLS``). A node in *node_urls* uses that URL; any
    other node's broker-supplied ``base_url`` must pass :func:`vet_node_url` (else
    :class:`GpuLeaseUnavailable`, a 503). A grant on another node with no URL at all is
    refused too: running it locally would load the model where the broker reserved nothing.
    """
    home_url = OLLAMA_URL if home_url is None else home_url
    node_urls = NODE_URLS if node_urls is None else node_urls
    if getattr(handle, "via", "local") != "broker":
        return home_url
    node = handle.node
    if node and node in node_urls:
        return node_urls[node]
    if not node or node == HOME_NODE:
        return home_url
    if not handle.base_url:
        raise GpuLeaseUnavailable(
            f"GPU broker placed the call on node {node!r} without a URL, and {node_urls_env} has none for it")
    return vet_node_url(handle.base_url)


@contextlib.asynccontextmanager
async def _broker_lease(*, target: str, kind: str, priority: str, caller: str, min_vram_mb: int,
                        model_mb: int | None, node: str | None) -> AsyncIterator[object | None]:
    """Hold a lease on *target* for the body; yields its handle, or ``None`` when calls go
    to the local service unleased (no broker configured, or a broker error other than a
    401/403: fails open).

    A refusal, a timeout or a 401/403 raises :class:`GpuLeaseUnavailable`. *node*
    constrains placement.
    """
    coord = coordinator()
    if coord.name == "none":
        yield None
        return

    from argus_cortex.gpu import GpuLeaseRefused, GpuLeaseTimeout
    from argus_cortex.gpu_broker import BrokerError
    from argus_cortex.gpu_wire import GpuConstraints

    cm = coord.alease(
        caller=caller or kind,
        min_vram_mb=min_vram_mb,
        model_mb=model_mb,
        priority=_effective_priority(priority),
        target=target,
        kind=kind,
        preemptible=False,
        constraints=GpuConstraints(node=node) if node else None,
    )
    try:
        handle = await cm.__aenter__()
    except GpuLeaseRefused as exc:
        raise GpuLeaseUnavailable(f"GPU broker refused {kind} on {target}: {exc}", retry_after=None) from exc
    except GpuLeaseTimeout as exc:
        raise GpuLeaseUnavailable(f"no GPU lease for {kind} on {target}: {exc}") from exc
    except BrokerError as exc:
        if _auth_refusal(exc):
            log.error("GPU broker rejected our credentials for %s on %s (%s); failing closed", kind, target, exc)
            raise GpuLeaseUnavailable(
                f"GPU broker rejected this service's credentials for {kind} on {target}: {exc}") from exc
        log.error("GPU broker error for %s on %s (%s); calling the local service unleased", kind, target, exc)
        yield None
        return

    # Everything after the grant runs inside the try, so the lease is released even if
    # the body (resolving the node's URL, logging the placement, the call) fails.
    try:
        yield handle
    except BaseException as exc:
        # Release the lease, then always re-raise: a lease whose __aexit__ returns truthy
        # must not swallow the body's error (the caller would proceed as if the call worked).
        await cm.__aexit__(type(exc), exc, exc.__traceback__)
        raise
    else:
        await cm.__aexit__(None, None, None)


@contextlib.asynccontextmanager
async def ollama_lease(model: str, *, kind: str, priority: str, caller: str = "") -> AsyncIterator[str]:
    """Hold an ``ollama:<model>`` lease for the body; yields the base URL to call."""
    async with _broker_lease(
        target=f"ollama:{model}", kind=kind, priority=priority, caller=caller,
        min_vram_mb=vram_mb(model), model_mb=model_mb(model),
        node=HOME_NODE if HOME_NODE and model in PINNED_MODELS else None,
    ) as handle:
        if handle is None:
            yield OLLAMA_URL
            return
        url = url_for(handle)
        if url != OLLAMA_URL:
            log.info("lease %s: %s on ollama:%s placed on %s (%s)", handle.lease_id, kind, model, handle.node, url)
        yield url


@contextlib.asynccontextmanager
async def service_lease(target: str, *, kind: str, priority: str, home_url: str, vram_mb: int,
                        model_mb: int | None = None, node_urls: dict[str, str] | None = None,
                        node_urls_env: str = "", pin_home: bool = False,
                        caller: str = "") -> AsyncIterator[str]:
    """Hold a lease on a service target (``xtts``) for the body; yields the base URL to call.

    *home_url* is this stack's own instance, used for a grant on ``ARGUS_GPU_HOME_NODE``
    (iris's ``base_url`` for it may be a gateway that only serves the resident contract)
    and whenever calls go unleased. A grant elsewhere uses *node_urls*, else the broker's
    vetted ``base_url``. *pin_home* keeps the work on the home node (a voice clone stored
    only here). Under a broker that needs ``ARGUS_GPU_HOME_NODE``: without it the pin can't be
    sent, so a pinned call is :class:`GpuLeaseUnavailable` rather than a lease on any node.
    """
    if pin_home and not HOME_NODE and coordinator().name != "none":
        raise GpuLeaseUnavailable(
            f"{kind} on {target} must stay on the home node, but ARGUS_GPU_HOME_NODE is unset", retry_after=None)
    async with _broker_lease(
        target=target, kind=kind, priority=priority, caller=caller,
        min_vram_mb=vram_mb, model_mb=model_mb,
        node=HOME_NODE if pin_home and HOME_NODE else None,
    ) as handle:
        if handle is None:
            yield home_url
            return
        url = url_for(handle, home_url, node_urls or {}, node_urls_env or "its node URLs")
        if url != home_url:
            log.info("lease %s: %s on %s placed on %s (%s)", handle.lease_id, kind, target, handle.node, url)
        yield url
