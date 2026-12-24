#!/usr/bin/env python3
"""
Minimal endpoint smoke test for rag-chat and rag-ingest.
Dependency-free (stdlib only).

Env: CHAT_URL / INGEST_URL are *base* URLs (defaults http://127.0.0.1:9150 and
http://127.0.0.1:9050). /chat needs auth, so set RAG_API_KEY (or CHAT_API_KEY)
to a key from /ui/api-keys unless the server runs with DEV_AUTH_BYPASS=1.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Tuple


def _http_url(url: str) -> str:
    """An operator-supplied endpoint must be http(s): urllib would also open file:// and others."""
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        raise SystemExit(f"not an http(s) URL: {url!r}")
    return url


_DEFAULT_PORTS = {"http": 80, "https": 443}
_SAFE_CROSS_ORIGIN_HEADERS = frozenset(
    {"accept", "accept-encoding", "accept-language", "content-type", "user-agent"}
)


class _SameOriginRedirect(urllib.request.HTTPRedirectHandler):
    """Follows http(s) redirects. On a redirect that leaves the request's scheme, host or port,
    strips every header outside ``_SAFE_CROSS_ORIGIN_HEADERS`` so credential headers
    (Authorization, X-API-Key, Api-Key, Cookie, etc.) never reach another origin
    (6c23642fb3, pack-agent-composer-848f4996ff)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        dest = urllib.parse.urlsplit(newurl)
        if dest.scheme not in ("http", "https"):
            return None
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is None:
            return None
        old = urllib.parse.urlsplit(req.full_url)
        old_origin = (
            old.scheme.lower(),
            (old.hostname or "").lower(),
            old.port or _DEFAULT_PORTS.get(old.scheme.lower()),
        )
        dest_origin = (
            dest.scheme.lower(),
            (dest.hostname or "").lower(),
            dest.port or _DEFAULT_PORTS.get(dest.scheme.lower()),
        )
        if old_origin != dest_origin:
            for hdrs in (new.headers, new.unredirected_hdrs):
                for key in list(hdrs.keys()):
                    if key.lower() not in _SAFE_CROSS_ORIGIN_HEADERS:
                        hdrs.pop(key, None)
        return new


def _http_opener() -> urllib.request.OpenerDirector:
    """urlopen's opener without the file:, ftp: and data: handlers, so a redirect can't leave http(s);
    a cross-origin redirect drops all headers outside the safe non-credential allowlist."""
    opener = urllib.request.OpenerDirector()
    proxies = {k: v for k, v in urllib.request.getproxies().items() if k in ("http", "https")}
    for handler in (
        urllib.request.ProxyHandler(proxies), urllib.request.UnknownHandler(),
        urllib.request.HTTPHandler(), urllib.request.HTTPSHandler(),
        urllib.request.HTTPDefaultErrorHandler(), _SameOriginRedirect(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(handler)
    return opener


CHAT_BASE = _http_url(os.environ.get("CHAT_URL", "http://127.0.0.1:9150"))
INGEST_BASE = _http_url(os.environ.get("INGEST_URL", "http://127.0.0.1:9050"))
API_KEY = os.environ.get("RAG_API_KEY") or os.environ.get("CHAT_API_KEY", "")


def _auth_headers() -> dict[str, str]:
    """Return auth headers if an API key is configured."""
    hdrs: dict[str, str] = {"Accept": "application/json", "Content-Type": "application/json"}
    if API_KEY:
        hdrs["Authorization"] = f"Bearer {API_KEY}"
    return hdrs


def _request(
    url: str, method: str = "GET", body: bytes | None = None, headers: dict[str, str] | None = None
) -> Tuple[int, Any]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with _http_opener().open(req, timeout=10) as resp:
            raw = resp.read()
            ctype = resp.headers.get("Content-Type", "")
            text = raw.decode("utf-8", errors="replace")
            if "application/json" in ctype:
                try:
                    return resp.status, json.loads(text or "{}")
                except ValueError:
                    # The endpoint answered: keep its status and show the body, never status 0.
                    return resp.status, text
            return resp.status, text
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", errors="replace")
        return e.code, msg
    except Exception as e:
        return 0, str(e)


def get_json(url: str) -> Tuple[int, Any]:
    return _request(url, "GET", None, _auth_headers())


def post_json(url: str, payload: dict[str, Any]) -> Tuple[int, Any]:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return _request(url, "POST", body, _auth_headers())


def check_health(name: str, url: str) -> bool:
    status, data = get_json(url)
    ok = status == 200
    print(f"{name}: {'OK' if ok else 'FAIL'} (status {status}) -> {data}")
    return ok


def check_chat() -> bool:
    payload = {"messages": [{"role": "user", "content": "Hello, test message."}]}
    status, data = post_json(f"{CHAT_BASE}/chat", payload)
    ok = status == 200
    
    # Handle both new (OpenAI-compatible) and old response formats
    if isinstance(data, str):
        snippet = data
    elif "choices" in data and data["choices"]:
        # New format: extract from choices[0].message.content
        snippet = data["choices"][0].get("message", {}).get("content", "")
    else:
        # Old format: direct content field
        snippet = data.get("content", "")
    
    print(f"rag-chat /chat: {'OK' if ok else 'FAIL'} (status {status}) -> {snippet}")
    return ok


def main() -> None:
    ok = True
    ok &= check_health("rag-chat /health", f"{CHAT_BASE}/health")
    ok &= check_chat()
    ok &= check_health("rag-ingest /health", f"{INGEST_BASE}/health")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
