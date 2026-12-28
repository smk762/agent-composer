"""Which audit API origins a repair request may point rag-chat at (issue #28).

``POST /api/repair/run`` accepts two client-supplied base URLs, ``audit_api_url`` and
``audit_api_base``, and the server sends requests to them: the generated patch for
validation, the pack fetch, git ops, and the resolved callback that carries
``AI_AUDIT_API_TOKEN``. A URL is accepted only when:

* it is ``http``/``https`` with a host, and
* its host is not link-local (169.254.0.0/16, fe80::/10, where cloud metadata services
  live), whatever the allowlist says, and
* its ``host:port`` equals a configured audit URL's (``AUDIT_API_URL``,
  ``AI_AUDIT_PUBLIC_BASE_URL``), or matches an ``AUDIT_API_ALLOWED_HOSTS`` entry
  (``host`` = any port, ``host:port`` = that port).

There is no wildcard. ``*`` used to mean "any host"; with read-only runs unauthenticated it
let any caller point the server at loopback or LAN services, so it is now ignored with a
warning: name each extra audit host instead.

Configured origins match on scheme, host *and* port: another port on the audit host is
another service, so it is not implied, and ``http://audit:443`` is not ``https://audit``.
Hosts are compared as written. IP literals in any form the socket layer accepts
(``2852039166``, ``0xA9FEA9FE``, ``169.254.43518``, a trailing dot, IPv4 inside IPv6)
are normalised before the link-local check.

A URL accepted through ``AUDIT_API_ALLOWED_HOSTS`` (not a configured origin) is also
resolved (``check_resolved``): it is refused when any address it resolves to is
link-local, or when it does not resolve.

That check runs before the job, so a name could still be re-pointed (DNS rebinding)
between it and the fetch. Every request to an audit URL therefore goes through
``audit_client``, whose ``PinnedTransport`` resolves the host again at connect time,
refuses the request when any address is link-local, and connects to the address it
checked (``Host`` and TLS SNI/certificate checks keep the name).
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from functools import lru_cache
from typing import Iterable, Optional
from urllib.parse import urlsplit

import httpx

log = logging.getLogger("rag-chat.repair")

_DEFAULT_PORTS = {"http": 80, "https": 443}

Origin = tuple[str, int]  # (lowercased host, port)


def _origin(url: str) -> Optional[Origin]:
    """(host, port) of an http(s) URL, or None when invalid or carrying userinfo/query/fragment/traversal."""
    raw = (url or "").strip()
    if "\\" in raw:
        return None
    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError:
        return None
    if (
        parts.scheme not in _DEFAULT_PORTS
        or not parts.hostname
        or port == 0
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or ".." in parts.path.split("/")
    ):
        return None
    return parts.hostname.lower(), port if port is not None else _DEFAULT_PORTS[parts.scheme]


def _same_origin(url: str, other: str) -> bool:
    """Same scheme, host and port: ``http://audit:443`` is not the configured ``https://audit``."""
    origin = _origin(url)
    if origin is None or origin != _origin(other):
        return False
    return urlsplit(url.strip()).scheme == urlsplit(other.strip()).scheme


@lru_cache(maxsize=8)
def parse_allowlist(raw: str, setting: str = "AUDIT_API_ALLOWED_HOSTS") -> frozenset:
    """``setting``'s value -> {(host, port or None)}. Bad entries, and ``*``, are logged once and skipped."""
    entries: set[tuple[str, Optional[int]]] = set()
    for item in (raw or "").split(","):
        item = item.strip().lower()
        if not item:
            continue
        if "*" in item:
            log.warning("%s: ignoring %r (wildcards are not supported; list each host)", setting, item)
            continue
        try:
            parts = urlsplit("//" + item)
            port = parts.port
        except ValueError:
            parts, port = None, None
        if (
            parts is None
            or not parts.hostname
            or parts.path
            or parts.username
            or parts.query
            or parts.fragment
            or parts.netloc.endswith(":")
        ):
            log.warning("%s: ignoring %r (expected host or host:port)", setting, item)
            continue
        entries.add((parts.hostname, port))
    return frozenset(entries)


_NAT64 = ipaddress.ip_network("64:ff9b::/96")


def _ip_literal(host: str) -> Optional[ipaddress._BaseAddress]:
    """The address a host string denotes as a literal, in any form ``inet_aton`` accepts, else None."""
    host = host.strip().rstrip(".").strip("[]")
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:  # decimal, hex, octal and short dotted forms: what getaddrinfo would connect to
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except (OSError, ValueError):
        return None


def _embedded_v4(ip: ipaddress._BaseAddress) -> Optional[ipaddress.IPv4Address]:
    """The IPv4 address an IPv6 address carries (mapped, 6to4, IPv4-compatible, NAT64), if any."""
    if not isinstance(ip, ipaddress.IPv6Address):
        return None
    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    if ip.sixtofour is not None:
        return ip.sixtofour
    packed = int(ip)
    if ip in _NAT64 or (packed >> 32 == 0 and packed > 0xFFFF):  # 64:ff9b::/96, ::a.b.c.d
        return ipaddress.IPv4Address(packed & 0xFFFFFFFF)
    return None


_METADATA_ADDRESSES = frozenset(
    ipaddress.ip_address(a) for a in ("fd00:ec2::254", "100.100.100.200")
)


def _address_is_link_local(ip: ipaddress._BaseAddress) -> bool:
    inner = _embedded_v4(ip)
    return (
        ip.is_link_local
        or ip in _METADATA_ADDRESSES
        or bool(inner and (inner.is_link_local or inner in _METADATA_ADDRESSES))
    )


def _is_link_local(host: str) -> bool:
    ip = _ip_literal(host)
    return ip is not None and _address_is_link_local(ip)


async def _resolve(host: str, port: int) -> list[str]:
    """Every address ``host`` resolves to (patched in tests)."""
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


async def check_resolved(url: str, field: str, *, configured: Iterable[str]) -> Optional[str]:
    """None when ``url``'s host does not resolve to a link-local address, else why (for a 422).

    Run after ``check_audit_url`` accepted ``url``. Configured origins are the operator's own
    and are not resolved; any other name must resolve, and to no link-local address.
    """
    origin = _origin(url)
    if origin is None:
        return f"{field} must be an http(s) URL with a host"
    if any(_same_origin(url, c) for c in configured if c):
        return None
    host, port = origin
    try:
        addresses = await _resolve(host, port)
    except (OSError, UnicodeError) as exc:
        return f"{field}: cannot resolve {host} ({exc})"
    if not addresses:
        return f"{field}: {host} resolves to no address"
    if _vetted_addresses(addresses) is None:
        return f"{field}: {host} resolves to a link-local address ({', '.join(addresses)}), which is never allowed"
    return None


def _vetted_addresses(addresses: Iterable[str]) -> Optional[list[ipaddress._BaseAddress]]:
    """``addresses`` parsed, or None when one is unparseable or link-local (or there are none)."""
    ips = [_ip_literal(a.split("%", 1)[0]) for a in addresses]
    if not ips or any(ip is None or _address_is_link_local(ip) for ip in ips):
        return None
    return ips


class PinnedTransport(httpx.AsyncBaseTransport):
    """Resolve each request's host itself, refuse link-local, and connect to the checked address.

    Closes the DNS-rebinding window between ``check_resolved`` and the fetch: the address
    vetted here is the one the socket connects to. A refusal is an ``httpx.ConnectError``,
    which the callers already treat as "audit API unreachable" (fail closed / fail soft).
    """

    def __init__(self, inner: Optional[httpx.AsyncBaseTransport] = None) -> None:
        # Without ``inner``, one connection pool per (scheme, name, port). The pinned request's
        # URL host is the IP, and httpcore keys pooled connections by that, while SNI and the
        # certificate check run only when a connection opens: one shared pool would send a
        # request for name B over a keep-alive connection opened (and verified) for name A
        # when both resolve to the same address. An ``inner`` given here is used for every
        # name (tests pass a mock).
        self._inner = inner
        self._pools: dict[tuple[str, str, int], httpx.AsyncBaseTransport] = {}

    def _pool(self, scheme: str, host: str, port: int) -> httpx.AsyncBaseTransport:
        if self._inner is not None:
            return self._inner
        key = (scheme, host.lower(), port)
        pool = self._pools.get(key)
        if pool is None:
            pool = self._pools[key] = httpx.AsyncHTTPTransport()
        return pool

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        port = request.url.port or _DEFAULT_PORTS.get(request.url.scheme, 80)
        inner = self._pool(request.url.scheme, host, port)
        literal = _ip_literal(host)
        if literal is not None:
            if _address_is_link_local(literal):
                raise httpx.ConnectError(f"link-local host {host} is never allowed", request=request)
            return await inner.handle_async_request(request)
        try:
            addresses = await _resolve(host, port)
        except (OSError, UnicodeError) as exc:
            raise httpx.ConnectError(f"cannot resolve {host} ({exc})", request=request) from exc
        vetted = _vetted_addresses(addresses)
        if vetted is None:
            # Not an outbound call: this is the SSRF guard refusing one. The f-string is the
            # error message, and ``request`` is the outgoing httpx.Request being vetted (every
            # resolved address checked, then pinned below; httpx sends each redirect hop
            # through here too), not client input.
            raise httpx.ConnectError(  # nosemgrep: request-url-outbound
                f"{host} resolves to a link-local or unusable address ({', '.join(addresses) or 'none'})",  # nosemgrep: request-url-outbound -- error text, no request is sent
                request=request,
            )
        # Send a copy addressed to the vetted IP. The Host header was set from the name when
        # the request was built; SNI and the certificate check use the name too, so only the
        # socket address changes. The caller's request keeps its URL: httpx resolves
        # redirects, same-origin checks and cookies against it, and those need the name.
        pinned = httpx.Request(
            request.method,
            request.url.copy_with(host=str(vetted[0])),
            headers=request.headers,
            stream=request.stream,
            extensions={**request.extensions, "sni_hostname": host},
        )
        return await inner.handle_async_request(pinned)

    async def aclose(self) -> None:
        pools = list(self._pools.values()) + ([self._inner] if self._inner is not None else [])
        self._pools.clear()
        for pool in pools:
            await pool.aclose()


def audit_client(**kwargs) -> httpx.AsyncClient:
    """An ``httpx.AsyncClient`` for audit API URLs, pinned through ``PinnedTransport``.

    ``trust_env=False``: an environment proxy would make the connection itself and
    bypass the pinned address. Callers can't switch the pinning off: a ``transport`` must
    be a ``PinnedTransport`` (tests wrap a mock in one), and proxy, mount and
    ``trust_env`` arguments are refused.
    """
    unpinned = [k for k in _UNPINNED_KWARGS if k in kwargs]
    if unpinned:
        raise TypeError(f"audit_client() refuses {', '.join(unpinned)}: it would bypass the pinned address")
    transport = kwargs.setdefault("transport", PinnedTransport())
    if not isinstance(transport, PinnedTransport):
        raise TypeError("audit_client() transport must be a PinnedTransport")
    return httpx.AsyncClient(trust_env=False, **kwargs)


_UNPINNED_KWARGS = ("proxy", "proxies", "mounts", "trust_env")


def check_audit_url(url: str, field: str, *, allowlist: str, configured: Iterable[str]) -> Optional[str]:
    """None when ``url`` may be used, else the reason it may not (for a 422)."""
    origin = _origin(url)
    if origin is None:
        return f"{field} must be an http(s) URL with a host"
    host, port = origin
    if _is_link_local(host):
        return f"{field}: link-local hosts ({host}) are never allowed"
    entries = parse_allowlist(allowlist)
    if (host, port) in entries or (host, None) in entries:
        return None
    if any(_same_origin(url, c) for c in configured if c):
        return None
    return (
        f"{field} host {host}:{port} is not allowed: use the configured audit API or add it to "
        f"AUDIT_API_ALLOWED_HOSTS on rag-chat"
    )


def audit_auth_headers(url: str, token: str) -> dict[str, str]:
    """``X-API-Token`` for *url*, or empty when the token must not travel in cleartext.

    pack-agent-composer-328f04ad4f: the default audit URL is plain HTTP. The token is sent
    only over HTTPS, to loopback, or to a host listed in ARGUS_PLAIN_HTTP_KEY_HOSTS.
    """
    if not token:
        return {}
    from argus_cortex.net import plaintext_credential_host

    refused = plaintext_credential_host(url)
    if refused is not None:
        log.error(
            "audit API token not sent to plain-http host %s; use https or list the host in "
            "ARGUS_PLAIN_HTTP_KEY_HOSTS",
            refused,
        )
        return {}
    return {"X-API-Token": token}
