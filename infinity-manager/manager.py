"""Idle manager for the Infinity embedding/reranker server.

FastAPI front (port INFINITY_MANAGER_PORT, default 7997) that lazily spawns an
``infinity_emb`` child process for INFINITY_MODEL_IDS on first request, reverse-proxies
all traffic to it, and stops it after INFINITY_IDLE_TIMEOUT seconds idle to free GPU
memory. Exposes /health plus /admin/status, /admin/wake and /admin/evict.
"""

import asyncio
import hmac
import logging
import os
import signal
import time
import unicodedata
import urllib.parse
from typing import AsyncIterator, Dict, List, Optional

import aiohttp
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from yarl import URL

logger = logging.getLogger("infinity-manager")

# Bind loopback by default so direct runs aren't exposed without auth; compose sets 0.0.0.0 on
# its internal Docker network while publishing only on host loopback.
LISTEN_HOST = os.getenv("INFINITY_MANAGER_HOST", "127.0.0.1")
LISTEN_PORT = int(os.getenv("INFINITY_MANAGER_PORT", "7997"))
CHILD_HOST = os.getenv("INFINITY_CHILD_HOST", "127.0.0.1")
CHILD_PORT = int(os.getenv("INFINITY_CHILD_PORT", "7998"))
IDLE_TIMEOUT_S = float(os.getenv("INFINITY_IDLE_TIMEOUT", "900"))
STARTUP_TIMEOUT_S = float(os.getenv("INFINITY_STARTUP_TIMEOUT", "180"))
REQUEST_TIMEOUT_S = float(os.getenv("INFINITY_REQUEST_TIMEOUT", "300"))
MAX_REQUEST_BYTES = int(os.getenv("INFINITY_MAX_REQUEST_BYTES", str(16 * 1024 * 1024)))
MAX_RESPONSE_BYTES = int(os.getenv("INFINITY_MAX_RESPONSE_BYTES", str(64 * 1024 * 1024)))

MODEL_IDS = [
    item.strip()
    for item in os.getenv("INFINITY_MODEL_IDS", "nomic-ai/CodeRankEmbed").split(",")
    if item.strip()
]
ENGINE = os.getenv("INFINITY_ENGINE", "torch")
DEVICE = os.getenv("INFINITY_DEVICE", "cuda")
EXTRA_ARGS = [item for item in os.getenv("INFINITY_EXTRA_ARGS", "").split(" ") if item]
CHILD_CMD = os.getenv("INFINITY_CHILD_CMD", "").strip()

# An IPv6 literal (INFINITY_CHILD_HOST=::1) needs brackets in a URL.
_CHILD_URL_HOST = f"[{CHILD_HOST}]" if ":" in CHILD_HOST and not CHILD_HOST.startswith("[") else CHILD_HOST
UPSTREAM = f"http://{_CHILD_URL_HOST}:{CHILD_PORT}"
HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
}
# aiohttp decompresses the upstream body (auto_decompress), so its encoding and length no longer
# describe what is sent on; the response computes its own Content-Length.
STALE_BODY_HEADERS = {"content-encoding", "content-length"}
# What RFC 3986 lets a path hold unescaped, besides letters, digits and ``-._~``.
_PATH_SAFE = "/:@!$&'()*+,;="


app = FastAPI(title="Infinity Idle Manager")

_lock = asyncio.Lock()
_process: Optional[asyncio.subprocess.Process] = None
_ready = False
_last_used = 0.0
_active_requests = 0
# The loop holds tasks only weakly: keep the reaper referenced so it can't be collected.
_reaper_task: Optional["asyncio.Task[None]"] = None


def _base_command() -> List[str]:
    if CHILD_CMD:
        return CHILD_CMD.split()

    command = ["infinity_emb", "v2"]
    for model_id in MODEL_IDS:
        command.extend(["--model-id", model_id])
    command.extend(["--port", str(CHILD_PORT), "--engine", ENGINE, "--device", DEVICE])
    command.extend(EXTRA_ARGS)
    return command


async def _is_ready() -> bool:
    try:
        timeout = aiohttp.ClientTimeout(total=2)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(f"{UPSTREAM}/health") as response:
                return response.status == 200
    except (aiohttp.ClientError, asyncio.TimeoutError):  # not up yet: the caller polls until its deadline
        return False


async def _start_locked() -> None:
    global _process, _ready
    if _running() and _ready:
        return

    if not _running():
        _ready = False
        command = _base_command()
        _process = await asyncio.create_subprocess_exec(
            *command,
            start_new_session=True,
        )

    try:
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while time.monotonic() < deadline:
            if _process is None or _process.returncode is not None:
                code = None if _process is None else _process.returncode
                raise RuntimeError(f"Infinity exited during startup with code {code}")
            if await _is_ready():
                _ready = True
                return
            await asyncio.sleep(1)

        await _stop_locked()
        raise RuntimeError("Infinity did not become healthy before startup timeout")
    except BaseException:
        # A cancelled wait (client disconnect, shutdown) must not leave a live child
        # that the next _start_locked treats as ready.
        _ready = False
        if _running():
            await _stop_locked()
        raise


async def _ensure_started() -> None:
    global _last_used
    async with _lock:
        await _start_locked()
        _last_used = time.time()


async def _stop_locked() -> bool:
    global _process, _ready
    _ready = False
    if not _process or _process.returncode is not None:
        _process = None
        return False

    pid = _process.pid
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        _process = None
        return False

    try:
        await asyncio.wait_for(_process.wait(), timeout=20)
    except asyncio.TimeoutError:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await _process.wait()

    _process = None
    return True


async def _idle_reaper() -> None:
    while True:
        await asyncio.sleep(5)
        if IDLE_TIMEOUT_S < 0:
            continue
        async with _lock:
            if not _process or _process.returncode is not None or _active_requests:
                continue
            if time.time() - _last_used >= IDLE_TIMEOUT_S:
                await _stop_locked()


def _reaper_done(task: "asyncio.Task[None]") -> None:
    """Log a reaper that died and start a new one, so idle models still get stopped."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is None:
        return
    logger.error("idle reaper crashed; restarting", exc_info=exc)
    _start_reaper()


def _start_reaper() -> None:
    global _reaper_task
    _reaper_task = asyncio.create_task(_idle_reaper())
    _reaper_task.add_done_callback(_reaper_done)


@app.on_event("startup")
async def startup() -> None:
    if not os.environ.get("ARGUS_ADMIN_TOKEN", "").strip():
        logger.warning("ARGUS_ADMIN_TOKEN is unset: admin POSTs answer 503")
    if os.getenv("INFINITY_PRELOAD", "1") == "1":
        await _ensure_started()
    _start_reaper()


@app.on_event("shutdown")
async def shutdown() -> None:
    global _reaper_task
    task, _reaper_task = _reaper_task, None
    if task is not None:
        task.remove_done_callback(_reaper_done)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    async with _lock:
        await _stop_locked()


def _require_admin(authorization: Optional[str] = Header(default=None)) -> None:
    """``Authorization: Bearer <ARGUS_ADMIN_TOKEN>`` on admin POSTs. Fails closed: with no
    token set they answer 503, and there is no opt-out (set a token for local dev too)."""
    token = os.environ.get("ARGUS_ADMIN_TOKEN", "").strip()
    if not token:
        raise HTTPException(503, detail="ARGUS_ADMIN_TOKEN is unset; admin routes are disabled")
    if not hmac.compare_digest((authorization or "").encode(), f"Bearer {token}".encode()):
        raise HTTPException(401, detail="admin token required")


def _running() -> bool:
    return bool(_process and _process.returncode is None)


def _model_state() -> str:
    return ("gpu" if DEVICE.startswith("cuda") else "cpu") if _running() else "unloaded"


def _idle_s() -> Optional[float]:
    """Seconds since the last request finished; None while busy or never used."""
    if not _last_used or _active_requests:
        return None
    return round(time.time() - _last_used, 1)


def _resident_gpu() -> Dict[str, object]:
    """``gpu`` block of the argus-iris resident contract. The manager holds no
    CUDA context, so free VRAM is left to iris's node agent."""
    running = _running()
    return {
        "loaded": running,
        "model_state": _model_state(),
        "idle_s": _idle_s(),
        "active": _active_requests,
        "free_vram_mb": None,
    }


@app.get("/health")
async def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "state": "running" if _running() else "evicted",
        "model_state": _model_state(),
        "busy": _active_requests > 0,
        "idle_s": _idle_s(),
        "managed": True,
        "idle_timeout": IDLE_TIMEOUT_S,
        "last_used": _last_used or None,
        "gpu": _resident_gpu(),
    }


@app.get("/admin/status")
async def admin_status() -> Dict[str, object]:
    running = _running()
    return {
        "state": "running" if running else "evicted",
        "managed": True,
        "pid": _process.pid if running and _process else None,
        "models": MODEL_IDS,
        "idle_timeout": IDLE_TIMEOUT_S,
        "last_used": _last_used or None,
        "upstream": UPSTREAM,
        "gpu": _resident_gpu(),
    }


@app.post("/admin/wake", dependencies=[Depends(_require_admin)])
async def admin_wake() -> Dict[str, object]:
    await _ensure_started()
    return await admin_status()


async def _stop_if_idle() -> Response | Dict[str, object]:
    async with _lock:
        if _active_requests:
            # Killing the child would fail the requests it is serving.
            return JSONResponse(
                status_code=409,
                content={"status": "busy", "active": _active_requests, "state": "running"},
            )
        stopped = await _stop_locked()
    status = await admin_status()
    status["evicted"] = stopped
    status["unloaded"] = stopped
    return status


@app.post("/admin/evict", dependencies=[Depends(_require_admin)])
async def admin_evict():
    """Stop the Infinity child (no CPU stage); 409 while requests are in flight."""
    return await _stop_if_idle()


@app.post("/admin/unload", dependencies=[Depends(_require_admin)])
async def admin_unload():
    """Alias of /admin/evict under the resident-contract name."""
    return await _stop_if_idle()


def _upstream_url(path: str) -> Optional[URL]:
    """Upstream URL for a proxied request, or None when it must not be proxied.

    The check only holds if the path it reads is the path the child receives, so nothing after it may
    rewrite the path: the URL is built here, already encoded, and the client sends it as it is.
    Percent-decode once more, refuse any residual ``%``, ``\\``, ``?``, ``#`` or control character,
    drop empty and ``.`` segments, refuse any ``..``, and block ``admin`` (case-insensitively).
    """
    decoded = urllib.parse.unquote(path)
    if any(char in "%\\?#" or unicodedata.category(char) == "Cc" for char in decoded):
        return None
    segments = decoded.split("/")
    if ".." in segments:
        return None
    kept = [segment for segment in segments if segment not in ("", ".")]
    if kept and kept[0].lower() == "admin":
        return None
    canonical = "/".join(kept)
    if canonical and decoded.endswith("/"):
        canonical += "/"
    return URL(f"{UPSTREAM}/{urllib.parse.quote(canonical, safe=_PATH_SAFE)}", encoded=True)


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _upstream_origin() -> tuple[str, set[str], int]:
    parsed = urllib.parse.urlsplit(UPSTREAM)
    scheme = (parsed.scheme or "http").lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    hosts = set(_LOOPBACK_HOSTS) if host in _LOOPBACK_HOSTS else {host}
    return scheme, hosts, port


def _client_location(location: str) -> Optional[str]:
    """Normalise a redirect Location for the client, or return None to drop unsafe targets.

    - Absolute URLs whose origin matches the upstream child (case-insensitively, including
      loopback aliases on the child's port) become a single-slash local path.
    - Relative paths that cannot be interpreted as protocol-relative (``//`` or ``/\\``)
      are kept as-is.
    - Non-upstream absolute URLs, protocol-relative URLs, backslash-prefixed URLs, and
      control characters are rejected (None) so the proxy never emits an open redirect.
    """
    raw = location.strip()
    if not raw or any(unicodedata.category(c) == "Cc" for c in raw):
        return None
    try:
        parsed = urllib.parse.urlsplit(raw)
        norm_parsed = urllib.parse.urlsplit(raw.replace("\\", "/"))
    except ValueError:
        return None
    if parsed.scheme or parsed.netloc or norm_parsed.scheme or norm_parsed.netloc:
        if parsed.scheme and parsed.hostname and parsed.username is None and parsed.password is None:
            u_scheme, u_hosts, u_port = _upstream_origin()
            scheme = parsed.scheme.lower()
            host = parsed.hostname.lower()
            try:
                port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
            except ValueError:
                return None
            if scheme == u_scheme and host in u_hosts and port == u_port:
                tail = urllib.parse.urlunsplit(("", "", parsed.path, parsed.query, parsed.fragment))
                return "/" + tail.lstrip("/\\")
        return None
    if raw.startswith(("//", "/\\", "\\")):
        return None
    return raw


async def _read_capped(chunks: AsyncIterator[bytes], limit: int, status: int, what: str) -> bytes:
    """All of *chunks*, or an HTTP *status* as soon as they pass *limit* bytes."""
    body = bytearray()
    async for chunk in chunks:
        if len(body) + len(chunk) > limit:
            raise HTTPException(status, detail=f"{what} is over {limit} bytes")
        body += chunk
    return bytes(body)


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def proxy(path: str, request: Request) -> Response:
    global _active_requests, _last_used
    upstream_url = _upstream_url(path)
    if upstream_url is None:
        raise HTTPException(404, detail="Not Found")

    # Before the child starts: a body that will be refused must not load a model.
    body = await _read_capped(request.stream(), MAX_REQUEST_BYTES, 413, "Request body")
    await _ensure_started()
    _active_requests += 1
    try:
        headers = {
            key: value
            for key, value in request.headers.items()
            if key.lower() not in HOP_BY_HOP_HEADERS and key.lower() != "host"
        }
        timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_S)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.request(
                request.method,
                # nosemgrep: request-url-outbound -- _upstream_url fixes the host to UPSTREAM
                upstream_url,
                # multi_items keeps repeated keys (?a=1&a=2); a Mapping would keep only the last.
                params=list(request.query_params.multi_items()),
                data=body,
                headers=headers,
                # A redirect is the client's to follow, through _upstream_url's check like any other request.
                allow_redirects=False,
            ) as upstream_response:
                content = await _read_capped(
                    upstream_response.content.iter_chunked(64 * 1024), MAX_RESPONSE_BYTES, 502, "Infinity's response"
                )
                response_headers = {
                    key: value
                    for key, value in upstream_response.headers.items()
                    if key.lower() not in HOP_BY_HOP_HEADERS and key.lower() not in STALE_BODY_HEADERS
                }
                for key in list(response_headers):
                    if key.lower() == "location":
                        safe_loc = _client_location(response_headers[key])
                        if safe_loc is None:
                            del response_headers[key]
                        else:
                            response_headers[key] = safe_loc
                content_type = upstream_response.headers.get("content-type")
                status_code = upstream_response.status
        return Response(
            content=content,
            status_code=status_code,
            headers=response_headers,
            media_type=content_type,
        )
    # Timeout first: aiohttp's own timeouts are both a ClientError and a TimeoutError.
    except asyncio.TimeoutError as exc:
        logger.warning("infinity timed out on %s %s", request.method, upstream_url.raw_path)
        raise HTTPException(504, detail="Infinity did not answer in time") from exc
    except aiohttp.ClientError as exc:
        logger.warning("infinity failed on %s %s: %s", request.method, upstream_url.raw_path, type(exc).__name__)
        raise HTTPException(502, detail="Infinity is unreachable or dropped the request") from exc
    finally:
        _last_used = time.time()
        _active_requests -= 1


if __name__ == "__main__":
    uvicorn.run(app, host=LISTEN_HOST, port=LISTEN_PORT)
