"""Voice proxy router — forwards STT and TTS requests to the voice sidecars.

TTS is a registry of interchangeable engines (e.g. local XTTS-v2, remote Miso)
that all speak the same sidecar contract. Every TTS endpoint accepts an
``engine`` selector (JSON field on synth requests, ``?engine=`` query param
elsewhere); omitting it uses the configured default engine.

A clone belongs to the rag-chat user who made or imported it (``app/voice_owners.py``): only that user and admins
can list, use, replace, download or delete it. To anyone else it is a missing clone.

Endpoints:
  GET  /api/voice/engines           — list configured TTS engines + the default
  POST /api/voice/transcribe        — proxy audio to Whisper STT
  POST /api/voice/synthesise        — proxy text to the selected TTS engine
  POST /api/voice/synthesise/stream — SSE: sentence-chunked TTS (one WAV/sentence)
  POST /api/voice/synthesise/pcm    — raw PCM passthrough for live playback
  POST /api/voice/analyze           — score candidate clips, recommend subset + order
  POST /api/voice/clone             — create a voice clone from one or more clips
  GET  /api/voice/clones            — list stored voice clones
  DELETE /api/voice/clones/{id}     — permanently delete a stored voice clone
  GET  /api/voice/clones/{id}/download — download a clone (prompt.pt + meta.json) as a zip
  POST /api/voice/clones/import     — import a downloaded voice archive (zip)
  GET  /api/voice/speakers          — list available TTS speakers
  GET  /api/voice/health            — fan-out health check (whisper + all engines)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import secrets
import time
import uuid
import wave
import weakref
from datetime import datetime, timedelta, timezone
from typing import Optional
from urllib.parse import quote, urlsplit

import httpx
from argus_cortex.net import plaintext_credential_host as _plaintext_host
from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.background import BackgroundTask

from app import voice_owners
from app.auth import is_admin, require_user
from app.db import get_db
from app.gpu_lease import GpuLeaseUnavailable, service_lease
from app.models.schemas import AuthContext
from app.repair.url_policy import audit_client, parse_allowlist
from app.uploads import read_upload
from app.upstream_errors import upstream_error
from app.config import (
    ECHO_API_TOKEN,
    ECHO_CLONE_TOKEN,
    MAX_SENTENCE_PAUSE_MS,
    TTS_DEFAULT_ENGINE,
    TTS_ENGINE_LABELS,
    TTS_ENGINES,
    TTS_FALLBACK_ENGINE,
    VOICE_S3_ACCESS_KEY_ID,
    VOICE_S3_BUCKET,
    VOICE_S3_ENDPOINT_URL,
    VOICE_S3_PUBLIC_URL,
    VOICE_S3_REHOST,
    VOICE_ARCHIVE_MAX_BYTES,
    VOICE_AUDIO_ALLOWED_HOSTS,
    VOICE_AUDIO_MAX_BYTES,
    VOICE_CLIP_MAX_BYTES,
    VOICE_MAX_CLIPS,
    VOICE_S3_SECRET_ACCESS_KEY,
    VOICE_TIMEOUT,
    WHISPER_URL,
    XTTS_LEASE_CPU_FALLBACK,
    XTTS_LEASE_KIND,
    XTTS_LEASE_MODEL_MB,
    XTTS_LEASE_VRAM_MB,
    XTTS_NODE_URLS,
    XTTS_TTS_URL,
    default_sentence_pause_ms,
    log,
    tts_engine_chain,
    tts_engine_url,
)

# Connection-level failures that mean "this engine/host is down" — safe to retry
# on the next engine in the fallback chain. HTTP error *responses* (4xx/5xx) are
# not retried: the engine is up and deliberately rejected the request.
_UNREACHABLE = (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.PoolTimeout)

# Failures of the *pacing* step that are safe to degrade from: a failed audio
# fetch (httpx), a WAV the stitcher can't read (wave/EOF/Value), or the voice
# bucket being down (botocore). Anything else is a bug and should surface.
_PACING_FAILURES = (httpx.HTTPError, wave.Error, EOFError, ValueError, BotoCoreError, ClientError)

router = APIRouter(prefix="/api/voice", tags=["voice"])

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

# Fields that are routing hints for *this* proxy, not part of the sidecar
# contract — stripped before forwarding the JSON body upstream. ``pause_ms`` is
# handled here (sentence pacing), never sent to the engine.
_PROXY_ONLY_FIELDS = {"engine", "pause_ms"}


def _require_whisper():
    if not WHISPER_URL:
        raise HTTPException(503, detail="WHISPER_URL not configured")


def _require_tts():
    if not TTS_ENGINES:
        raise HTTPException(503, detail="No TTS engine configured")


def _token_refused(service: str) -> HTTPException:
    """An engine's 401 as a 502: it is about rag-chat's token, not the caller's key.

    Relayed as it is, the UI would ask a signed-in user to sign in again.
    """
    log.error("voice: %s refused rag-chat's token (ECHO_API_TOKEN or ECHO_CLONE_TOKEN: unset, not sent or wrong)", service)
    return HTTPException(502, detail=f"{service} refused rag-chat's token")


def _upstream_error(exc: httpx.HTTPError, service: str) -> HTTPException:
    """Map a failed sidecar call to a client-facing error instead of a bare 500.

    An HTTP error response keeps its status and body (the sidecar's own message),
    except a 401 (``_token_refused``);
    a timeout is a 504 and any other transport failure a 503. Transport errors
    are logged here, not echoed: their text names internal hosts and ports.
    """
    if isinstance(exc, httpx.HTTPStatusError):
        if exc.response.status_code == 401:
            return _token_refused(service)
        return upstream_error(exc.response, service)
    log.warning("voice: %s request failed: %r", service, exc)
    if isinstance(exc, httpx.TimeoutException):
        return HTTPException(504, detail=f"{service} timed out")
    return HTTPException(503, detail=f"{service} unreachable")


def _clone_auth(base: str) -> dict:
    """The bearer header for an engine's clone routes: ECHO_CLONE_TOKEN, or nothing when it is unset.

    argus-echo closes /clone-voice, /clones/import, /clones/{id}/download and DELETE /clones/{id} to anything but a
    named consumer's token. The token never goes over plain http to a host nobody allowed: that is a 503 here, before
    any request, with the engine's host in the log and not in the answer.
    """
    if not ECHO_CLONE_TOKEN:
        return {}
    refused = _plaintext_host(base)
    if refused is not None:
        log.error(
            # The variable is named after the host placeholder, never its value: only the host is logged.
            "voice: clone routes on %s are plain http, so rag-chat's ECHO_CLONE_TOKEN was not sent; use an https "
            "engine URL or list the host in ARGUS_PLAIN_HTTP_KEY_HOSTS",
            refused,
        )
        raise HTTPException(503, detail="TTS server is not reachable securely for clone management")
    return {"Authorization": f"Bearer {ECHO_CLONE_TOKEN}"}


def _caller_auth(url: str, payload: Optional[dict] = None) -> dict:
    """The bearer header for a synthesis, clip analysis or transcription call, or nothing.

    Speech in a stored clone's voice (``payload`` names one) carries ECHO_CLONE_TOKEN: an engine reads an owned clone
    only for its owner, and takes that token as a caller's too. Everything else, and a clone when that token is
    unset, carries ECHO_API_TOKEN, which echo requires off loopback. Where a token can't go (plain http to a host
    nobody allowed) the call is made without it: an engine that needs one refuses the call itself.
    """
    if ECHO_CLONE_TOKEN and (payload or {}).get("voice_clone_id"):
        name, token = "ECHO_CLONE_TOKEN", ECHO_CLONE_TOKEN
    else:
        name, token = "ECHO_API_TOKEN", ECHO_API_TOKEN
    if not token:
        return {}
    refused = _plaintext_host(url)
    if refused is not None:
        log.warning(
            "voice: %s is plain http, so rag-chat's %s was not sent and the engine may refuse the call; use an https "
            "engine URL or list the host in ARGUS_PLAIN_HTTP_KEY_HOSTS",
            refused, name,
        )
        return {}
    return {"Authorization": f"Bearer {token}"}


def _clone_token_withheld(url: str, payload: dict, status: int, body: str) -> Optional[HTTPException]:
    """A 503 when an engine says it has no such clone and rag-chat had to withhold ECHO_CLONE_TOKEN from it.

    An engine answers 422 "Voice clone not found" for an owned clone it isn't shown the owner's token for, which
    sends the caller looking for a clone that is there. Any other refusal, or one with the token sent, is None.
    """
    if status != 422 or "clone not found" not in body.lower():
        return None
    if not ECHO_CLONE_TOKEN or not payload.get("voice_clone_id") or _plaintext_host(url) is None:
        return None
    return HTTPException(
        503,
        detail="The TTS engine did not find this voice clone, and rag-chat could not send it the clone token: the "
        "engine's URL is plain http and its host is not in ARGUS_PLAIN_HTTP_KEY_HOSTS",
    )


def _synth_error(exc: httpx.HTTPStatusError, name: str, url: str, payload: dict) -> HTTPException:
    """``_upstream_error`` for a synthesis call, except a clone refused for want of its token (a 503)."""
    withheld = _clone_token_withheld(url, payload, exc.response.status_code, exc.response.text)
    return withheld or _upstream_error(exc, f"TTS engine {name}")


def warn_unsent_echo_tokens() -> None:
    """Called at startup: name each configured engine that won't be sent rag-chat's echo tokens.

    Its URL is plain http to a host missing from ARGUS_PLAIN_HTTP_KEY_HOSTS, so its clone routes answer 503 and an
    engine that needs a token refuses speech and transcription. Not a startup failure: an engine without tokens works.
    """
    if not (ECHO_CLONE_TOKEN or ECHO_API_TOKEN):
        return
    for name, url in {"whisper": WHISPER_URL, **TTS_ENGINES}.items():
        try:
            refused = _plaintext_host(url) if url else None
        except ValueError:  # an unclosed IPv6 bracket, say: that engine fails when called, not the whole startup
            log.warning("voice: the URL configured for %s is malformed", name)
            continue
        if refused is not None:
            log.warning(
                "voice: %s (%s) is plain http and not in ARGUS_PLAIN_HTTP_KEY_HOSTS, so rag-chat's echo tokens won't "
                "be sent to it. Use an https URL, or list the host if you trust the network: the tokens then travel "
                "in cleartext", name, refused,
            )


def _clone_upstream_error(exc: httpx.HTTPError) -> HTTPException:
    """``_upstream_error`` for a clone route, except the engine's 401.

    That 401 is about rag-chat's token, not the caller's key: relayed as it is, the UI would ask a signed-in user to
    sign in again. It becomes a 502 that says which side is misconfigured.
    """
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 401:
        log.error("voice: the TTS engine refused rag-chat's clone token (ECHO_CLONE_TOKEN unset, or not in its list)")
        return HTTPException(502, detail="TTS server refused rag-chat's clone token")
    return _upstream_error(exc, "TTS server")


# Error bodies are relayed only in part (upstream_error caps them), so read no more than this of one.
_ERROR_BODY_CAP = 64 * 1024


class _TooLarge(Exception):
    """An upstream body passed its byte cap."""


_PACING_FAILURES = _PACING_FAILURES + (_TooLarge,)


async def _read_capped(r: httpx.Response, cap: int, *, truncate: bool = False) -> bytes:
    """Read a streamed body up to *cap* bytes: past it, stop (``truncate``) or raise :class:`_TooLarge`.

    A declared Content-Length over the cap is refused before any of the body is read. Content-Length
    counts wire bytes, so that pre-check only holds for an identity-encoded body; a compressed one is
    measured by the streaming cap below, on the decoded bytes the cap is enforced on."""
    encoding = (r.headers.get("content-encoding") or "").strip().lower()
    declared = (r.headers.get("content-length") or "").strip()
    # ASCII digits only: str.isdigit() also takes "²", which int() then refuses (36323b6b17).
    if (
        not truncate
        and encoding in ("", "identity")
        and declared.isascii()
        and declared.isdigit()
        and int(declared) > cap
    ):
        raise _TooLarge()
    buf = bytearray()
    async for chunk in r.aiter_bytes():
        buf += chunk
        if len(buf) > cap:
            if truncate:
                return bytes(buf[:cap])
            raise _TooLarge()
    return bytes(buf)


def _json_body(r: httpx.Response, service: str):
    """The sidecar's JSON body, or a 502 when a 2xx answer isn't JSON."""
    try:
        return r.json()
    except ValueError:
        log.warning("voice: %s returned a non-JSON body (status %s)", service, r.status_code)
        raise HTTPException(502, detail=f"{service} returned an invalid response")


def _no_engine_error(last_exc: Optional[Exception], slots: Optional["_EngineSlots"] = None) -> HTTPException:
    """Every engine in the chain was unreachable: log why, tell the client only that.

    When the GPU broker refused one of them, its reason is the useful answer: the
    client learns the GPU is busy, not that the voice stack is down."""
    log.warning("voice: no reachable TTS engine (last error: %r)", last_exc)
    if slots is not None and slots.refusal is not None:
        return _lease_error(slots.refusal)
    return HTTPException(503, detail="No reachable TTS engine")


def _lease_error(exc: GpuLeaseUnavailable) -> HTTPException:
    headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
    return HTTPException(503, detail=exc.detail, headers=headers)


class _EngineSlots:
    """The argus-iris leases a request holds on the engines it calls (#79).

    Only the local XTTS engine is leased (target ``xtts``): the other engines are
    remote services that manage their own GPU. ``open()`` returns the base URL and
    payload to call, or ``None`` when the broker refused XTTS and the caller should
    try the next engine in its chain (the refusal is kept in ``refusal``). On the
    last engine a refusal becomes a CPU run on the local XTTS
    (``XTTS_LEASE_CPU_FALLBACK``), else a 503 with the broker's reason. Leases are
    released by ``drop()`` (that engine failed) or when the slots close.
    """

    def __init__(self, priority: str = "interactive") -> None:
        self.priority = priority
        self.refusal: Optional[GpuLeaseUnavailable] = None
        self._stacks: dict[str, contextlib.AsyncExitStack] = {}

    async def __aenter__(self) -> "_EngineSlots":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    async def open(self, name: str, base: str, payload: dict, *, last: bool) -> Optional[tuple[str, dict]]:
        if name != "xtts" or base != XTTS_TTS_URL:
            return base, payload
        await self.drop(name)
        stack = contextlib.AsyncExitStack()
        try:
            url = await stack.enter_async_context(service_lease(
                "xtts", kind=XTTS_LEASE_KIND, priority=self.priority, caller="voice",
                home_url=base, vram_mb=XTTS_LEASE_VRAM_MB, model_mb=XTTS_LEASE_MODEL_MB,
                node_urls=XTTS_NODE_URLS, node_urls_env="XTTS_NODE_URLS",
                # A clone is stored for this XTTS: another node's instance can't load it.
                pin_home=bool(payload.get("voice_clone_id")),
            ))
        except GpuLeaseUnavailable as exc:
            await stack.aclose()
            self.refusal = exc
            if not last:
                log.warning("voice: no GPU lease for engine=%s (%s), trying next", name, exc.detail)
                return None
            if XTTS_LEASE_CPU_FALLBACK:
                log.warning("voice: no GPU lease for engine=%s (%s); running on its CPU", name, exc.detail)
                return base, {**payload, "device": "cpu"}
            raise _lease_error(exc) from exc
        except BaseException:
            await stack.aclose()
            raise
        self._stacks[name] = stack
        return url, payload

    async def drop(self, name: str) -> None:
        stack = self._stacks.pop(name, None)
        if stack is not None:
            await stack.aclose()

    async def aclose(self) -> None:
        while self._stacks:
            await self._stacks.popitem()[1].aclose()


def _tts_base(engine: Optional[str]) -> str:
    """Resolve the upstream base URL for a (possibly unknown) engine name."""
    base = tts_engine_url(engine)
    if not base:
        raise HTTPException(503, detail="No TTS engine configured")
    return base


# ── Rendered-audio re-hosting ────────────────────────────────────────────────
# A remote engine (e.g. Miso on another subnet) returns an audio_url on its own
# host, which a LAN browser may not reach. When the shared voice bucket is
# configured, re-host such audio into MinIO so playback always comes from the
# same S3_PUBLIC_URL origin the XTTS sidecar uses.

_voice_s3_client = None


def _voice_s3():
    global _voice_s3_client
    if _voice_s3_client is None:
        import boto3

        _voice_s3_client = boto3.client(
            "s3",
            endpoint_url=VOICE_S3_ENDPOINT_URL,
            aws_access_key_id=VOICE_S3_ACCESS_KEY_ID,
            aws_secret_access_key=VOICE_S3_SECRET_ACCESS_KEY,
        )
    return _voice_s3_client


def _same_origin(url: str, base: str) -> bool:
    """Same scheme, host and port. A plain prefix test let ``…/voice`` match ``…/voice-xtts``
    by accident, and would re-host every clip from another bucket on the same store."""
    a, b = urlsplit(url), urlsplit(base)
    return bool(a.netloc) and (a.scheme, a.netloc.lower()) == (b.scheme, b.netloc.lower())


class _AudioHostRefused(httpx.RequestError):
    """The engine named an audio URL rag-chat may not fetch. Pacing degrades from it; the engine isn't down."""


def _audio_origin(url: str) -> Optional[tuple[str, str, int]]:
    """(scheme, host, port) as httpx, which sends the request, reads them; None unless http(s) with a host."""
    try:
        u = httpx.URL(url)
    except (httpx.InvalidURL, TypeError):
        return None
    if u.scheme not in ("http", "https") or not u.host:
        return None
    return u.scheme, u.host.lower(), u.port or (443 if u.scheme == "https" else 80)


def _may_fetch_audio(url: str, engine_url: str) -> bool:
    """Whether ``url`` is on the engine that answered, a configured engine, the voice store or a listed host.

    Engines and store match on the whole origin: another port on those machines is another service (Qdrant runs
    beside MinIO).
    """
    origin = _audio_origin(url)
    if origin is None:
        return False
    trusted = (engine_url, *TTS_ENGINES.values(), VOICE_S3_ENDPOINT_URL, VOICE_S3_PUBLIC_URL)
    if any(origin == _audio_origin(t) for t in trusted if t):
        return True
    _, host, port = origin
    allowed = parse_allowlist(VOICE_AUDIO_ALLOWED_HOSTS, "VOICE_AUDIO_ALLOWED_HOSTS")
    return (host, port) in allowed or (host, None) in allowed


def _media_type(content_type: str) -> str:
    """The bare type of a Content-Type, lower case and ASCII: httpx refuses to build a header from anything else, and
    the parameters are the engine's words."""
    return content_type.split(";", 1)[0].strip().lower().encode("ascii", "ignore").decode("ascii")


async def _fetch_audio(url: str, engine_url: str) -> httpx.Response:
    """GET a clip from the URL the engine at ``engine_url`` answered with. That URL is the engine's word, not config,
    and the clip ends up in a public bucket, so only an origin ``_may_fetch_audio`` knows is fetched. The fetch is also
    pinned like an audit URL's: never link-local (cloud metadata), by address or by name, and no redirect is followed.
    The body is read only up to ``VOICE_AUDIO_MAX_BYTES``, and the whole download gets ``VOICE_TIMEOUT``: past it,
    :class:`httpx.ReadTimeout`.
    """
    if not _may_fetch_audio(url, engine_url):
        raise _AudioHostRefused(
            f"{url!r} is not on a configured engine or the voice store; list its host in VOICE_AUDIO_ALLOWED_HOSTS"
        )

    async def download() -> httpx.Response:
        async with audit_client(timeout=VOICE_TIMEOUT) as client:
            async with client.stream("GET", url) as r:
                r.raise_for_status()
                data = await _read_capped(r, VOICE_AUDIO_MAX_BYTES)
                # `data` is decoded: upstream's Content-Encoding and Content-Length describe the wire body, not this one.
                headers = {"content-type": _media_type(r.headers.get("content-type", ""))}
                return httpx.Response(r.status_code, headers=headers, content=data, request=r.request)

    try:
        # httpx's timeout is per read: a body that trickles would otherwise hold the request open for good.
        return await asyncio.wait_for(download(), VOICE_TIMEOUT)
    except asyncio.TimeoutError:
        raise httpx.ReadTimeout(f"audio download took over {VOICE_TIMEOUT}s") from None


# What a re-hosted clip may be published as (the bucket is public), with the extension its key gets.
_AUDIO_TYPES = {
    "audio/wav": "wav", "audio/mpeg": "mp3", "audio/ogg": "ogg", "audio/flac": "flac",
    "audio/webm": "webm", "audio/mp4": "m4a", "audio/aac": "aac",
}
_AUDIO_TYPE_ALIASES = {
    "audio/x-wav": "audio/wav", "audio/wave": "audio/wav", "audio/vnd.wave": "audio/wav",
    "audio/mp3": "audio/mpeg", "audio/x-flac": "audio/flac", "audio/x-m4a": "audio/mp4",
    "audio/x-aac": "audio/aac",
    "audio/opus": "audio/ogg",  # what speech servers call an Ogg file holding Opus
}


async def _rehost_audio_url(audio_url: Optional[str], engine_url: str) -> Optional[str]:
    """Return a browser-reachable URL for a rendered clip.

    If re-hosting is disabled, the URL is empty, or it's already served from the
    object store browsers reach (S3_PUBLIC_URL's origin: any bucket there, such as
    echo's per-engine voice-xtts), the URL is returned untouched. Otherwise
    the clip is downloaded and re-uploaded to the voice bucket under the same
    ``generated/voice/`` prefix the XTTS sidecar uses, and the S3_PUBLIC_URL is
    returned. ``engine_url`` is the engine that answered with the clip.
    Best-effort: any failure (a host rag-chat may not fetch from is one) or an
    audio type outside ``_AUDIO_TYPES`` falls back to the original URL so synthesis never breaks on a re-host hiccup.
    """
    if not VOICE_S3_REHOST or not audio_url:
        return audio_url
    if _same_origin(audio_url, VOICE_S3_PUBLIC_URL):
        return audio_url
    try:
        r = await _fetch_audio(audio_url, engine_url)
        data = r.content
        # The type alone, from the allowlist: never a page or script, nor the engine's parameters.
        content_type = _media_type(r.headers.get("content-type", ""))
        content_type = _AUDIO_TYPE_ALIASES.get(content_type, content_type)
        if content_type not in _AUDIO_TYPES:
            if content_type.startswith("audio/"):  # some other format: calling it WAV would break playback
                log.warning("voice: not re-hosting %s: unlisted audio type %r", audio_url, content_type)
                return audio_url
            content_type = "audio/wav"
        key = f"generated/voice/{uuid.uuid4().hex}.{_AUDIO_TYPES[content_type]}"
        await asyncio.to_thread(
            lambda: _voice_s3().put_object(
                Bucket=VOICE_S3_BUCKET, Key=key, Body=data, ContentType=content_type
            )
        )
        new_url = f"{VOICE_S3_PUBLIC_URL}/{key}"
        log.info("voice: rehosted audio (%d bytes) %s -> %s", len(data), audio_url, new_url)
        return new_url
    except Exception as exc:
        log.warning("voice: audio re-host failed (%s); serving original url %s", exc, audio_url)
        return audio_url


# ── Sentence pacing (inter-sentence breath) ──────────────────────────────────
# CSM-style engines (Miso) run multi-sentence text as one fast utterance with no
# gap between sentences, and ignore emotion/speed. To add a "breath", the proxy
# can synthesise each sentence separately and stitch the clips with a silence
# gap, then re-host the combined WAV in the shared voice bucket.

def _concat_wavs_with_gaps(wav_blobs: list[bytes], gap_ms: int) -> tuple[bytes, float]:
    """Concatenate same-format PCM WAV blobs with ``gap_ms`` silence between them.

    Returns ``(combined_wav_bytes, total_seconds)``. All blobs must share sample
    rate / width / channels; a mismatch raises ``ValueError`` so the caller can
    fall back to a single-shot render instead of emitting a garbled WAV.
    """
    import io

    frames: list[bytes] = []
    params = None
    for blob in wav_blobs:
        with wave.open(io.BytesIO(blob), "rb") as w:
            got = w.getparams()
            if params is None:
                params = got
            elif (got.nchannels, got.sampwidth, got.framerate, got.comptype) != (
                params.nchannels,
                params.sampwidth,
                params.framerate,
                params.comptype,
            ):
                raise ValueError(
                    "WAV format mismatch: "
                    f"{got.nchannels}ch/{got.sampwidth}B/{got.framerate}Hz "
                    f"vs {params.nchannels}ch/{params.sampwidth}B/{params.framerate}Hz"
                )
            frames.append(w.readframes(w.getnframes()))

    if params is None:
        raise ValueError("no audio to concatenate")

    gap_frames = max(0, int(params.framerate * gap_ms / 1000))
    # 8-bit WAV PCM is unsigned (silence = 0x80); wider widths are signed (0x00).
    fill = b"\x80" if params.sampwidth == 1 else b"\x00"
    silence = fill * (gap_frames * params.sampwidth * params.nchannels)

    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(params.nchannels)
        w.setsampwidth(params.sampwidth)
        w.setframerate(params.framerate)
        for i, fr in enumerate(frames):
            if i > 0 and silence:
                w.writeframes(silence)
            w.writeframes(fr)

    frame_bytes = params.sampwidth * params.nchannels
    total_frames = sum(len(f) // frame_bytes for f in frames) + gap_frames * max(0, len(frames) - 1)
    return out.getvalue(), total_frames / params.framerate


async def _synthesise_paced(chain, base_payload: dict, sentences: list[str], gap_ms: int) -> dict:
    """Render each sentence on a single resolved engine, stitch with silence.

    Resolves a reachable engine on the first sentence (walking the fallback
    chain) and stays on it, so the whole utterance keeps one voice. Uploads the
    combined WAV to the voice bucket and returns the standard synth response.
    """
    resolved: Optional[tuple] = None
    wav_blobs: list[bytes] = []
    last_exc: Optional[Exception] = None

    # One lease spans every sentence, so the utterance stays on one GPU and one voice.
    async with httpx.AsyncClient(timeout=VOICE_TIMEOUT) as client, _EngineSlots() as slots:
        for sentence in sentences:
            candidates = [resolved[:2]] if resolved else list(chain)
            blob = None
            for idx, (name, base) in enumerate(candidates):
                if resolved:
                    engine_url, extra = resolved[2], resolved[3]
                else:
                    slot = await slots.open(name, base, base_payload, last=idx == len(candidates) - 1)
                    if slot is None:
                        continue
                    engine_url, extra = slot
                payload = {**extra, "text": sentence}
                try:
                    r = await client.post(
                        f"{engine_url}/synthesise", json=payload, headers=_caller_auth(engine_url, payload)
                    )
                    r.raise_for_status()
                except _UNREACHABLE as exc:
                    last_exc = exc
                    await slots.drop(name)
                    log.warning("voice: paced engine=%s unreachable, trying next: %s", name, exc)
                    continue
                except httpx.HTTPStatusError as exc:
                    raise _synth_error(exc, name, engine_url, payload)
                data = r.json()
                url = data.get("audio_url")
                if not url:
                    raise HTTPException(502, detail="engine returned no audio_url to pace")
                try:
                    ar = await _fetch_audio(url, engine_url)
                except _UNREACHABLE as exc:
                    if resolved:
                        raise
                    # The engine answered but its audio host can't be reached:
                    # treat it like an unreachable engine and try the next one.
                    last_exc = exc
                    await slots.drop(name)
                    log.warning("voice: paced engine=%s audio fetch unreachable, trying next: %s", name, exc)
                    continue
                # Any other fetch failure (an httpx.HTTPError) propagates to
                # synthesise(), whose _PACING_FAILURES handler degrades to a
                # single-shot render rather than a 500.
                resolved = (name, base, engine_url, extra)
                blob = ar.content
                break
            if blob is None:
                raise _no_engine_error(last_exc, slots)
            wav_blobs.append(blob)

    combined, total_seconds = await asyncio.to_thread(_concat_wavs_with_gaps, wav_blobs, gap_ms)
    key = f"generated/voice/{uuid.uuid4().hex}.wav"
    await asyncio.to_thread(
        lambda: _voice_s3().put_object(
            Bucket=VOICE_S3_BUCKET, Key=key, Body=combined, ContentType="audio/wav"
        )
    )
    return {
        "audio_url": f"{VOICE_S3_PUBLIC_URL}/{key}",
        "duration": round(total_seconds, 3),
        "duration_seconds": round(total_seconds, 3),
        "format": "wav",
        "engine": resolved[0] if resolved else None,
        "paced": True,
        "pause_ms": gap_ms,
        "sentences": len(sentences),
    }


# ── Request / response models ────────────────────────────────────────────────

class SynthesiseRequest(BaseModel):
    text: str
    engine: Optional[str] = None
    voice_clone_id: Optional[str] = None
    speaker: Optional[str] = None
    voice_description: Optional[str] = None
    instruction: Optional[str] = None
    emotion: str = "neutral"
    language: str = Field(default="en")
    # Playback rate hint forwarded to the engine (reliable on XTTS; Miso accepts
    # it but doesn't honour it reliably). None → engine default.
    speed: Optional[float] = None
    # Proxy-side sentence pacing: silence (ms) inserted between sentences so
    # multi-sentence text gets a breath. None → per-engine default (Miso on).
    # 0 disables. Requires the shared voice bucket to store the stitched result.
    pause_ms: Optional[int] = None


class SynthesiseStreamRequest(BaseModel):
    """Same as SynthesiseRequest but explicitly for streaming."""
    text: str
    engine: Optional[str] = None
    voice_clone_id: Optional[str] = None
    speaker: Optional[str] = None
    voice_description: Optional[str] = None
    instruction: Optional[str] = None
    emotion: str = "neutral"
    language: str = Field(default="en")
    speed: Optional[float] = None


# ── Endpoints ────────────────────────────────────────────────────────────────

@router.get("/engines")
async def engines():
    """List the configured TTS engines and which one is the default.

    The UI uses this to populate the engine picker; every other voice endpoint
    accepts the returned ``id`` as an ``engine`` selector (query param or JSON
    field). Internal URLs are intentionally not exposed.
    """
    return {
        "engines": [
            {
                "id": name,
                "label": TTS_ENGINE_LABELS.get(name, name),
                "default": name == TTS_DEFAULT_ENGINE,
                "fallback": name == TTS_FALLBACK_ENGINE,
            }
            for name in TTS_ENGINES
        ],
        "default": TTS_DEFAULT_ENGINE,
        "fallback": TTS_FALLBACK_ENGINE or None,
    }


@router.post("/transcribe", dependencies=[Depends(require_user)])
async def transcribe(
    audio: UploadFile = File(...),
    language: Optional[str] = Query(default=None),
):
    """Proxy audio to Whisper STT on Dragon."""
    _require_whisper()

    audio_bytes = await read_upload(audio, "audio", VOICE_CLIP_MAX_BYTES)
    files = {"audio": (audio.filename or "audio.webm", audio_bytes, audio.content_type or "audio/webm")}
    params = {}
    if language:
        params["language"] = language

    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=VOICE_TIMEOUT) as client:
            r = await client.post(
                f"{WHISPER_URL}/transcribe", files=files, params=params, headers=_caller_auth(WHISPER_URL)
            )
            r.raise_for_status()
    except httpx.HTTPError as exc:
        raise _upstream_error(exc, "Whisper STT")

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    data = _json_body(r, "Whisper STT")
    log.info("voice: transcribe elapsed=%dms lang=%s", elapsed_ms, data.get("language"))
    return data


@router.post("/synthesise")
async def synthesise(
    req: SynthesiseRequest, user: AuthContext = Depends(require_user), db: AsyncSession = Depends(get_db)
):
    """Proxy text to the selected TTS engine (falling back if it's unreachable)."""
    _require_tts()
    chain = tts_engine_chain(req.engine)
    if not chain:
        raise HTTPException(503, detail="No TTS engine configured")
    chain = await _engines_for_clone(db, user, chain, req.voice_clone_id)
    payload = req.model_dump(exclude_none=True, exclude=_PROXY_ONLY_FIELDS)

    t0 = time.monotonic()

    # Sentence pacing: when a per-sentence breath is wanted (explicit pause_ms or
    # the engine's default, e.g. Miso), render sentences separately and stitch
    # them with silence. Needs the voice bucket to host the combined clip and
    # only helps when there's more than one sentence.
    sentences = [s.strip() for s in _SENTENCE_RE.split(req.text) if s.strip()]
    gap_ms = req.pause_ms if req.pause_ms is not None else default_sentence_pause_ms(chain[0][0])
    if gap_ms and gap_ms > 0 and len(sentences) > 1 and VOICE_S3_REHOST:
        gap_ms = min(int(gap_ms), MAX_SENTENCE_PAUSE_MS)
        base_payload = {k: v for k, v in payload.items() if k != "text"}
        try:
            data = await _synthesise_paced(chain, base_payload, sentences, gap_ms)
        except HTTPException:
            raise
        except _PACING_FAILURES as exc:
            # Pacing is cosmetic. A non-PCM WAV, a failed audio fetch, or a bucket
            # that is down must not turn a working synth into a 500, so fall back
            # to a single-shot render (as re-hosting already does).
            log.warning("voice: paced synthesis failed (%s); using single-shot render", exc)
        else:
            log.info(
                "voice: synthesise paced engine=%s sentences=%d gap=%dms elapsed=%dms duration=%.1fs",
                data.get("engine"), len(sentences), gap_ms,
                int((time.monotonic() - t0) * 1000), data.get("duration", 0),
            )
            return data

    last_exc: Optional[Exception] = None
    async with _EngineSlots() as slots:
        for idx, (name, base) in enumerate(chain):
            slot = await slots.open(name, base, payload, last=idx == len(chain) - 1)
            if slot is None:
                continue
            url, body = slot
            try:
                async with httpx.AsyncClient(timeout=VOICE_TIMEOUT) as client:
                    # nosemgrep: request-url-outbound -- base URL is a configured engine's, looked up by name
                    r = await client.post(f"{url}/synthesise", json=body, headers=_caller_auth(url, body))
                    r.raise_for_status()
            except _UNREACHABLE as exc:
                last_exc = exc
                await slots.drop(name)
                log.warning("voice: synthesise engine=%s unreachable, trying next: %s", name, exc)
                continue
            except httpx.HTTPStatusError as exc:
                raise _synth_error(exc, name, url, body)
            break
        else:
            raise _no_engine_error(last_exc, slots)

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    data = r.json()
    if data.get("audio_url"):
        data["audio_url"] = await _rehost_audio_url(data["audio_url"], url)
    log.info(
        "voice: synthesise engine=%s elapsed=%dms duration=%.1fs",
        name, elapsed_ms, data.get("duration", 0),
    )
    return data


@router.post("/synthesise/stream")
async def synthesise_stream(
    req: SynthesiseStreamRequest, user: AuthContext = Depends(require_user), db: AsyncSession = Depends(get_db)
):
    """SSE streaming TTS — split text into sentences and synthesise each chunk.

    Each SSE event contains a JSON object with the audio_url for one chunk,
    or an error/done sentinel.
    """
    _require_tts()
    chain = tts_engine_chain(req.engine)
    if not chain:
        raise HTTPException(503, detail="No TTS engine configured")
    chain = await _engines_for_clone(db, user, chain, req.voice_clone_id)

    sentences = [s.strip() for s in _SENTENCE_RE.split(req.text) if s.strip()]
    if not sentences:
        sentences = [req.text]

    base_payload = req.model_dump(exclude_none=True, exclude={"text", *_PROXY_ONLY_FIELDS})

    async def event_stream():
        # Resolve a reachable engine on the first chunk (walking the fallback
        # chain), then stay on it for the remaining sentences so a stream never
        # mixes voices mid-utterance. Its GPU lease (XTTS) spans the whole stream.
        resolved: Optional[tuple] = None
        async with _EngineSlots() as slots:
            for i, sentence in enumerate(sentences):
                candidates = [resolved[:2]] if resolved else list(chain)
                sent = False
                for idx, (name, base) in enumerate(candidates):
                    if resolved:
                        url, extra = resolved[2], resolved[3]
                    else:
                        try:
                            slot = await slots.open(name, base, base_payload, last=idx == len(candidates) - 1)
                        except HTTPException as exc:
                            # The 200 is out: say why in the stream (the broker's reason).
                            event = {"error": exc.detail, "status": exc.status_code, "chunk_index": i}
                            yield f"data: {json.dumps(event)}\n\n"
                            return
                        if slot is None:
                            continue
                        url, extra = slot
                    payload = {**extra, "text": sentence}
                    try:
                        async with httpx.AsyncClient(timeout=VOICE_TIMEOUT) as client:
                            r = await client.post(
                                f"{url}/synthesise", json=payload, headers=_caller_auth(url, payload)
                            )
                            r.raise_for_status()
                        data = r.json()
                        if data.get("audio_url"):
                            data["audio_url"] = await _rehost_audio_url(data["audio_url"], url)
                        resolved = (name, base, url, extra)
                        data["chunk_index"] = i
                        data["text"] = sentence
                        data["engine"] = name
                        yield f"data: {json.dumps(data)}\n\n"
                        sent = True
                        break
                    except _UNREACHABLE as exc:
                        await slots.drop(name)
                        log.warning("voice: stream engine=%s unreachable, trying next: %s", name, exc)
                        continue
                    except httpx.HTTPStatusError as exc:
                        # The upstream body and exception text can name internal
                        # hosts: log them, send the client only the status.
                        status = exc.response.status_code
                        if status == 401:  # rag-chat's token, not the caller's key
                            status = _token_refused(f"TTS engine {name}").status_code
                        log.warning("voice: stream engine=%s HTTP %s: %s", name, status, exc.response.text[:500])
                        error = "TTS engine error"
                        withheld = _clone_token_withheld(url, payload, status, exc.response.text)
                        if withheld is not None:
                            status, error = withheld.status_code, withheld.detail
                        yield f"data: {json.dumps({'error': error, 'status': status, 'chunk_index': i})}\n\n"
                        return
                    except Exception as exc:
                        log.warning("voice: stream engine=%s failed: %r", name, exc)
                        yield f"data: {json.dumps({'error': 'TTS engine error', 'chunk_index': i})}\n\n"
                        return
                if not sent:
                    error = slots.refusal.detail if slots.refusal is not None else "No reachable TTS engine"
                    yield f"data: {json.dumps({'error': error, 'status': 503, 'chunk_index': i})}\n\n"
                    return
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/synthesise/pcm")
async def synthesise_pcm(
    req: SynthesiseRequest, user: AuthContext = Depends(require_user), db: AsyncSession = Depends(get_db)
):
    """Low-latency passthrough of the TTS sidecar's raw PCM stream.

    Proxies `{TTS_URL}/synthesise/stream` byte-for-byte (24 kHz mono float32,
    `pcm_f32le`) so the browser can begin playback on the first chunk (~0.2 s)
    instead of waiting for whole-sentence WAVs. Forwards the upstream audio
    layout headers. The XTTS-v2 and Miso sidecars implement this; an engine that
    doesn't returns 404, and that (or a 5xx) moves on to the next engine in the
    chain. The last engine's error surfaces here as an upstream error.
    """
    _require_tts()
    chain = tts_engine_chain(req.engine)
    if not chain:
        raise HTTPException(503, detail="No TTS engine configured")
    chain = await _engines_for_clone(db, user, chain, req.voice_clone_id)

    payload = req.model_dump(exclude_none=True, exclude=_PROXY_ONLY_FIELDS)

    # Open the upstream stream, walking the fallback chain on connection errors. The
    # engine's GPU lease (XTTS) is held until the stream closes; live playback is
    # realtime work for the broker.
    client = httpx.AsyncClient(timeout=VOICE_TIMEOUT)  # resource-leak: closed by _close(), the response background task
    slots = _EngineSlots(priority="realtime")
    upstream = None
    last_exc: Optional[Exception] = None
    try:
        for idx, (name, base) in enumerate(chain):
            slot = await slots.open(name, base, payload, last=idx == len(chain) - 1)
            if slot is None:
                continue
            url, body = slot
            try:
                upstream_req = client.build_request(
                    "POST", f"{url}/synthesise/stream", json=body, headers=_caller_auth(url, body)
                )
                upstream = await client.send(upstream_req, stream=True)
            except _UNREACHABLE as exc:
                last_exc = exc
                await slots.drop(name)
                log.warning("voice: pcm engine=%s unreachable, trying next: %s", name, exc)
                continue
            except httpx.HTTPError as exc:
                raise _upstream_error(exc, "TTS engine")
            # An engine without streaming (404) or failing (5xx) hands over to the
            # next one; the last engine's error is relayed below. Other statuses
            # (e.g. a 4xx for a bad request) would fail on every engine alike.
            status = upstream.status_code
            if idx < len(chain) - 1 and (status == 404 or status >= 500):
                await upstream.aclose()
                upstream = None
                last_exc = HTTPException(status, detail="TTS stream error")
                await slots.drop(name)
                log.warning("voice: pcm engine=%s answered %d, trying next", name, status)
                continue
            break
        if upstream is None:
            raise _no_engine_error(last_exc, slots)
        if upstream.status_code != 200:
            refusal = await upstream.aread()
            await upstream.aclose()
            if upstream.status_code == 401:
                raise _token_refused(f"TTS engine {name}")
            detail = refusal.decode(errors="ignore") or "TTS stream error"
            withheld = _clone_token_withheld(url, body, upstream.status_code, detail)
            if withheld is not None:
                raise withheld
            raise HTTPException(upstream.status_code, detail=detail)
    except BaseException:
        await slots.aclose()
        await client.aclose()
        raise

    headers = {
        "X-Sample-Rate": upstream.headers.get("x-sample-rate", "24000"),
        "X-Audio-Format": upstream.headers.get("x-audio-format", "pcm_f32le"),
        "X-Channels": upstream.headers.get("x-channels", "1"),
        "Cache-Control": "no-store",
    }

    t0 = time.monotonic()

    closed = False

    async def _close():
        # Idempotent; runs from body_iter's finally and again as the response's
        # background task, which Starlette runs even if the body is never
        # iterated (a generator that never started never runs its finally).
        nonlocal closed
        if closed:
            return
        closed = True
        # Each step runs even if an earlier one raises (a network error while
        # draining, or cancellation), so the client's pool is always closed.
        try:
            await upstream.aclose()
        finally:
            try:
                await client.aclose()
            finally:
                await slots.aclose()
        log.info("voice: synthesise/pcm streamed elapsed=%dms", int((time.monotonic() - t0) * 1000))

    async def body_iter():
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await _close()

    return StreamingResponse(
        body_iter(), media_type="application/octet-stream", headers=headers, background=BackgroundTask(_close)
    )


@router.get("/speakers", dependencies=[Depends(require_user)])
async def speakers(engine: Optional[str] = Query(default=None)):
    """List available TTS speakers for the selected engine."""
    _require_tts()
    base = _tts_base(engine)

    try:
        async with httpx.AsyncClient(timeout=VOICE_TIMEOUT) as client:
            # nosemgrep: request-url-outbound -- base URL is a configured engine's, looked up by name
            r = await client.get(f"{base}/speakers")
            r.raise_for_status()
    except httpx.HTTPError as exc:  # timeout -> 504, other transport -> 503, HTTP status relayed
        raise _upstream_error(exc, "TTS server")

    return r.json()


_SLUG_RE = re.compile(r"[^a-z0-9]+")


_COMPANION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _companion_segment(companion_id: str) -> str:
    """``companion_id`` as one URL path segment for the sidecar, or a 400.

    Starlette has already percent-decoded it, so ``..``, ``?`` or ``#`` here would rewrite the upstream
    path or query. Sidecars only accept ``[A-Za-z0-9_-]{1,64}``; quoting is belt and braces.
    ``fullmatch``, not ``match``: ``$`` also matches before a trailing newline, which
    would let ``alice%0A`` through into the upstream path and response headers.
    """
    if not isinstance(companion_id, str) or not _COMPANION_ID_RE.fullmatch(companion_id):
        raise HTTPException(400, detail="companion_id must be 1-64 characters of A-Z, a-z, 0-9, _ or -")
    return quote(companion_id, safe="")


async def _read_clips(audio: list[UploadFile]) -> list:
    """Multipart ``audio`` entries for the sidecar; too many clips, or one too large, is a 413."""
    if len(audio) > VOICE_MAX_CLIPS:
        raise HTTPException(413, detail=f"At most {VOICE_MAX_CLIPS} clips per request")
    files = []
    for i, clip in enumerate(audio):
        data = await read_upload(clip, f"clip {i + 1}", VOICE_CLIP_MAX_BYTES)
        files.append(
            ("audio", (clip.filename or f"clip-{i}.wav", data, clip.content_type or "audio/wav"))
        )
    return files


async def _clone_exists(base: str, companion_id: str) -> Optional[bool]:
    """Whether the engine already lists ``companion_id``; None if its clone list can't be read."""
    try:
        async with httpx.AsyncClient(timeout=VOICE_TIMEOUT) as client:
            r = await client.get(f"{base}/clones")
            r.raise_for_status()
            listed = r.json().get("clones")
    except (httpx.HTTPError, ValueError, AttributeError):
        return None
    if not isinstance(listed, list):
        return None
    return any(isinstance(c, dict) and c.get("companion_id") == companion_id for c in listed)


async def _clone_stored(base: str, companion_id: str, auth: dict) -> Optional[bool]:
    """Whether the engine holds ``companion_id``, asked for by id; None if it doesn't say (a refused token is a 502).

    An engine leaves a clone it can't read just then out of its list, so the list alone doesn't prove one gone. Only
    the status is read, never the archive.
    """
    try:
        async with httpx.AsyncClient(timeout=VOICE_TIMEOUT) as client:
            # nosemgrep: request-url-outbound -- base URL is a configured engine's, looked up by name
            async with client.stream("GET", f"{base}/clones/{_companion_segment(companion_id)}/download", headers=auth) as r:
                status = r.status_code
                if status == 401:
                    r.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise _clone_upstream_error(exc)
    except httpx.HTTPError:
        return None
    return False if status == 404 else True if status < 300 else None


# One lock per (engine, companion_id): the existence check and the engine's /clone-voice run
# under it, so a second create can't land between them and overwrite the first (rag-chat runs
# one uvicorn worker). Weak values: a lock goes once no request holds it.
_clone_locks: "weakref.WeakValueDictionary[tuple[str, str], asyncio.Lock]" = weakref.WeakValueDictionary()


def _clone_lock(base: str, companion_id: str) -> asyncio.Lock:
    lock = _clone_locks.get((base, companion_id))
    if lock is None:
        lock = _clone_locks[(base, companion_id)] = asyncio.Lock()
    return lock


def _engine_name(engine: Optional[str]) -> str:
    """The name of the engine ``_tts_base(engine)`` calls: an unknown one means the default."""
    name = (engine or "").strip().lower()
    return name if name in TTS_ENGINES else TTS_DEFAULT_ENGINE


def _no_such_clone() -> HTTPException:
    # Another user's clone and a missing one get the same answer.
    return HTTPException(404, detail="Voice clone not found")


async def _may_use_clone(db: AsyncSession, user: AuthContext, engine: str, companion_id: str) -> bool:
    return is_admin(user) or await voice_owners.owner_of(db, engine, companion_id) == user.user_id


async def _engines_for_clone(db: AsyncSession, user: AuthContext, chain: list, voice_clone_id: Optional[str]) -> list:
    """``chain`` without the engines where ``voice_clone_id`` isn't the user's: the same id on a fallback engine can
    be someone else's voice. A 404 when none is left."""
    if not voice_clone_id or is_admin(user):
        return chain
    companion_id = voice_owners.companion_of(voice_clone_id)
    owned = await voice_owners.engines_owned(db, companion_id, user.user_id) if companion_id else set()
    allowed = [(name, base) for name, base in chain if name in owned]
    if not allowed:
        raise _no_such_clone()
    return allowed


def _surely_not_stored(exc: httpx.HTTPError) -> bool:
    """Whether a failed /clone-voice call certainly stored nothing: the engine refused it (a 4xx) or was never
    reached. After a timeout (a 408 too), a dropped connection or any 5xx the clone may be stored, or still land."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code < 500 and exc.response.status_code != 408
    return isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))


def _clone_pending(companion_id: str) -> HTTPException:
    # A 403, as for a stored clone of someone else's: the clone page answers a 409 with an offer to overwrite.
    return HTTPException(
        403, detail=f"Voice clone '{companion_id}' may still be being made for someone else; choose another name"
    )


async def _reserve_owner(db: AsyncSession, engine: str, companion_id: str, user_id: str) -> datetime:
    """Record the owner before the engine is called, and that the create is pending: a clone the engine stores after
    rag-chat gave up waiting has its maker as owner, and nobody else can take the id before it lands.
    Returns until when it is pending."""
    until = datetime.now(timezone.utc) + timedelta(seconds=VOICE_TIMEOUT) + voice_owners.PENDING_FOR
    try:
        await voice_owners.set_owner(db, engine, companion_id, user_id, until)
    except SQLAlchemyError as exc:
        log.error("voice: owner of clone %s on %s could not be saved: %r", companion_id, engine, exc)
        raise HTTPException(503, detail="The voice clone's owner could not be saved, so no clone was made")
    return until


async def _undo_reserve(
    db: AsyncSession, engine: str, companion_id: str, reserved: tuple[str, datetime],
    owner: Optional[str], pending: Optional[datetime],
) -> None:
    """Put the owner row back as it was before a create that stored nothing under this id; ``owner`` None, no row.
    Only while the row is still what ``_reserve_owner`` wrote: an import may have stored its own voice meanwhile."""
    try:
        await voice_owners.put_back(db, engine, companion_id, reserved, owner, pending)
    except SQLAlchemyError as exc:
        log.warning("voice: owner row of clone %s on %s could not be put back: %r", companion_id, engine, exc)


def _owner_not_saved(engine: str, companion_id: str, exc: SQLAlchemyError) -> HTTPException:
    log.error("voice: clone %s on %s is stored, but its owner could not be saved: %r", companion_id, engine, exc)
    return HTTPException(
        503, detail="The voice clone was stored, but its owner could not be saved; ask an admin to assign it"
    )


async def _record_owner(
    db: AsyncSession, engine: str, stored: object, sent_id: str, user_id: str, pending: Optional[datetime] = None
) -> Optional[str]:
    """Record ``user_id`` as the owner of the clone an engine just stored, under the id its answer names
    (an import takes its id from the archive). Returns that id. ``pending`` is that of an earlier create of
    ``sent_id`` that may still land."""
    answer = stored if isinstance(stored, dict) else {}
    companion_id = voice_owners.companion_of(answer.get("voice_clone_id"))
    companion_id = companion_id or voice_owners.companion_of(answer.get("companion_id")) or sent_id
    if not companion_id:
        log.error("voice: engine %s named no id for a stored clone, so it has no owner (admins only)", engine)
        return None
    try:
        await voice_owners.set_owner(db, engine, companion_id, user_id, pending if companion_id == sent_id else None)
    except SQLAlchemyError as exc:
        raise _owner_not_saved(engine, companion_id, exc)
    return companion_id


async def _record_import(db: AsyncSession, engine: str, stored: object, user_id: str) -> None:
    """``_record_owner`` for an import, whose id is only known once it is stored. If someone else's create of that id
    may still land, neither may own it: the voice there is the importer's now and could be the other's later. The row
    stays, as nobody's, so the id is still held until then."""
    answer = stored if isinstance(stored, dict) else {}
    companion_id = voice_owners.companion_of(answer.get("voice_clone_id"))
    companion_id = companion_id or voice_owners.companion_of(answer.get("companion_id"))
    pending = None
    if companion_id:
        try:
            owner, pending = await voice_owners.owner_and_pending(db, engine, companion_id)
            taken = pending is not None and owner != user_id
            if taken:
                await voice_owners.set_owner(db, engine, companion_id, voice_owners.NOBODY, pending)
        except SQLAlchemyError as exc:
            raise _owner_not_saved(engine, companion_id, exc)
        if taken:
            log.error("voice: clone %s on %s was imported while another user's was being made; it has no owner now "
                      "(admins only)", companion_id, engine)
            raise HTTPException(
                409, detail=f"The archive was stored, but someone else's voice clone '{companion_id}' may still be "
                            "being made and would replace it. In about an hour, ask an admin to assign it"
            )
    await _record_owner(db, engine, stored, companion_id or "", user_id, pending)


def _slugify(name: str) -> str:
    # TTS sidecars accept companion ids of at most 64 chars ([A-Za-z0-9_-]).
    slug = _SLUG_RE.sub("-", (name or "").strip().lower()).strip("-")[:64].strip("-")
    # Random, not the clock: two nameless clones in one second would share a timestamp id.
    return slug or f"voice-{secrets.token_hex(6)}"


@router.post("/clone")
async def clone_voice(
    audio: list[UploadFile] = File(...),
    voice_name: str = Form(...),
    companion_id: Optional[str] = Form(default=None),
    reference_text: str = Form(default=""),
    replace: bool = Form(default=False),
    engine: Optional[str] = Query(default=None),
    user: AuthContext = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Create a voice clone from one or more reference clips on the chosen engine.

    Forwards every uploaded clip to the engine's `/clone-voice`. XTTS averages
    the speaker embedding across clips for a more robust clone than a single
    short take; Miso is one-shot (best single clip). `companion_id` defaults to
    a slug of `voice_name`.

    Needs an authenticated caller: a clone is biometric data written into the
    engine's clone store (like import, download and delete).

    Overwriting is destructive, so the guard lives here rather than in the
    engine (not every engine has one): an id the engine already lists answers
    409 unless `replace` is true, and a 403 when it is someone else's, whatever
    `replace` says. If the engine's clone list can't be read, the clone goes
    ahead, as with `replace`, for the id's owner or an admin; for anyone else it
    is a 503, since the id could be someone's. The owner is recorded before the
    engine is called, so a clone stored after a timeout is still its maker's,
    and until it can no longer land the id is a 403 for everyone else.
    """
    _require_tts()
    base = _tts_base(engine)
    name = _engine_name(engine)
    auth = _clone_auth(base)

    if not audio:
        raise HTTPException(422, detail="At least one reference clip is required")

    cid = (companion_id or "").strip() or _slugify(voice_name)
    _companion_segment(cid)

    files = await _read_clips(audio)
    form = {
        "companion_id": cid,
        "voice_name": voice_name,
        "reference_text": reference_text,
        "replace": "true" if replace else "false",
    }

    async with _clone_lock(base, cid):
        # Checked under the lock, right before the engine call, so the check still holds when
        # the clone is written.
        owner, pending = await voice_owners.owner_and_pending(db, name, cid)
        mine = is_admin(user) or owner == user.user_id
        exists = await _clone_exists(base, cid) if not (replace and mine) else None
        if exists is False and owner != user.user_id:
            # An unlisted clone may still be stored: the recorded owner's, or one with no owner (admins only).
            exists = await _clone_stored(base, cid, auth)
        if exists and not mine:
            raise HTTPException(403, detail=f"Voice clone '{cid}' belongs to someone else; choose another name")
        if exists is None and not mine:
            raise HTTPException(503, detail="The TTS server's clone list can't be read, so this name can't be checked")
        if exists and not replace:
            raise HTTPException(409, detail=f"Voice clone '{cid}' already exists; send replace=true to overwrite it")
        if exists is False and pending and owner != user.user_id:
            raise _clone_pending(cid)

        # An admin who replaces a user's clone doesn't take it over; a row left by a clone that is gone doesn't count.
        new_owner = owner if owner is not None and exists is not False else user.user_id
        kept_owner = owner if new_owner == owner else None  # whose the id is again if nothing is stored under it
        reserved = (new_owner, await _reserve_owner(db, name, cid, new_owner))

        t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=VOICE_TIMEOUT) as client:
                # nosemgrep: request-url-outbound -- base URL is a configured engine's, looked up by name
                r = await client.post(f"{base}/clone-voice", files=files, data=form, headers=auth)
                r.raise_for_status()
        except httpx.HTTPError as exc:
            if _surely_not_stored(exc):
                await _undo_reserve(db, name, cid, reserved, kept_owner, pending)
            raise _clone_upstream_error(exc)
        data = _json_body(r, "TTS server")
        # Again: the engine may have chosen another id, or an import may have taken this one meanwhile.
        stored_as = await _record_owner(db, name, data, cid, new_owner, pending)
        if stored_as != cid:
            await _undo_reserve(db, name, cid, reserved, kept_owner, pending)

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    log.info(
        "voice: clone engine=%s elapsed=%dms id=%s clips=%d",
        engine or TTS_DEFAULT_ENGINE, elapsed_ms, cid, len(audio),
    )
    return data


@router.post("/analyze", dependencies=[Depends(require_user)])
async def analyze_clips(
    audio: list[UploadFile] = File(...),
    engine: Optional[str] = Query(default=None),
):
    """Score candidate reference clips on the chosen engine (no clone created).

    Forwards clips to the engine's `/analyze-clips`, which returns a per-clip
    quality/consistency score, a recommended subset, and an optimal ordering.
    """
    _require_tts()
    base = _tts_base(engine)

    if not audio:
        raise HTTPException(422, detail="No clips provided")

    files = await _read_clips(audio)

    t0 = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=VOICE_TIMEOUT) as client:
            # nosemgrep: request-url-outbound -- base URL is a configured engine's, looked up by name
            r = await client.post(f"{base}/analyze-clips", files=files, headers=_caller_auth(base))
            r.raise_for_status()
    except httpx.HTTPError as exc:
        raise _upstream_error(exc, "TTS server")

    log.info("voice: analyze elapsed=%dms clips=%d", int((time.monotonic() - t0) * 1000), len(audio))
    return _json_body(r, "TTS server")


@router.get("/clones")
async def clones(
    engine: Optional[str] = Query(default=None),
    user: AuthContext = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """List the caller's voice clones on the selected TTS engine; an admin gets every clone."""
    _require_tts()
    base = _tts_base(engine)

    try:
        async with httpx.AsyncClient(timeout=VOICE_TIMEOUT) as client:
            # nosemgrep: request-url-outbound -- base URL is a configured engine's, looked up by name
            r = await client.get(f"{base}/clones")
            r.raise_for_status()
    except httpx.HTTPError as exc:  # timeout -> 504, other transport -> 503, HTTP status relayed
        raise _upstream_error(exc, "TTS server")

    data = _json_body(r, "TTS server")
    if is_admin(user):
        return data
    listed = data.get("clones") if isinstance(data, dict) else None
    owned = await voice_owners.owned_ids(db, _engine_name(engine), user.user_id)
    return {
        "clones": [
            c for c in (listed if isinstance(listed, list) else [])
            if isinstance(c, dict) and c.get("companion_id") in owned
        ]
    }


@router.post("/clones/import")
async def import_clone(
    archive: UploadFile = File(...),
    voice_name: str = Form(default=""),
    companion_id: Optional[str] = Form(default=None),
    engine: Optional[str] = Query(default=None),
    user: AuthContext = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Import a previously downloaded voice archive (zip) into the chosen engine.

    Needs a user: it writes into the engine's clone store. The archive is
    forwarded as-is; echo's engine validates and extracts its members, picks the
    clone's id, and refuses one it already has (409), so an import never
    replaces anyone's clone. The caller owns the imported clone, unless someone
    else's create of that id may still land on it: that is a 403 when the form
    names the id, and a 409 when only the archive does, where the clone is
    stored and only admins reach it.
    """
    _require_tts()
    base = _tts_base(engine)
    name = _engine_name(engine)
    auth = _clone_auth(base)

    wanted = (companion_id or "").strip()
    if wanted:
        owner, pending = await voice_owners.owner_and_pending(db, name, wanted)
        if pending and owner != user.user_id:
            raise _clone_pending(wanted)

    data = await read_upload(archive, "archive", VOICE_ARCHIVE_MAX_BYTES)
    files = {"archive": (archive.filename or "voice.zip", data, archive.content_type or "application/zip")}
    form = {"voice_name": voice_name or "", "companion_id": companion_id or ""}

    try:
        async with httpx.AsyncClient(timeout=VOICE_TIMEOUT) as client:
            # nosemgrep: request-url-outbound -- base URL is a configured engine's, looked up by name
            r = await client.post(f"{base}/clones/import", files=files, data=form, headers=auth)
            r.raise_for_status()
    except httpx.HTTPError as exc:  # timeout -> 504, other transport -> 503, HTTP status relayed
        raise _clone_upstream_error(exc)

    data = _json_body(r, "TTS server")
    await _record_import(db, name, data, user.user_id)
    return data


@router.get("/clones/{companion_id}/download")
async def download_clone(
    companion_id: str,
    engine: Optional[str] = Query(default=None),
    user: AuthContext = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Download a clone's latents + metadata sidecar as a zip (its owner or an admin: biometric data)."""
    segment = _companion_segment(companion_id)
    _require_tts()
    base = _tts_base(engine)
    if not await _may_use_clone(db, user, _engine_name(engine), companion_id):
        raise _no_such_clone()
    auth = _clone_auth(base)

    url = f"{base}/clones/{segment}/download"
    try:
        async with httpx.AsyncClient(timeout=VOICE_TIMEOUT) as client:
            # nosemgrep: request-url-outbound -- base URL is a configured engine's, looked up by name
            async with client.stream("GET", url, headers=auth) as r:
                if r.status_code >= 400:
                    # Only the start of an error body is ever relayed: read no more than that.
                    head = await _read_capped(r, _ERROR_BODY_CAP, truncate=True)
                    req = httpx.Request("GET", url)
                    raise httpx.HTTPStatusError(
                        f"clone download answered {r.status_code}", request=req,
                        response=httpx.Response(r.status_code, content=head, request=req),
                    )
                content = await _read_capped(r, VOICE_ARCHIVE_MAX_BYTES)
    except _TooLarge:
        log.warning("voice: clone %s download exceeds VOICE_ARCHIVE_MAX_BYTES (%d)", segment, VOICE_ARCHIVE_MAX_BYTES)
        raise HTTPException(502, detail="TTS server sent a clone archive larger than this server accepts")
    except httpx.HTTPError as exc:  # timeout -> 504, other transport -> 503, HTTP status relayed
        raise _clone_upstream_error(exc)

    return Response(
        content=content,
        media_type="application/zip",
        # The validated segment, never the raw id: nothing request-supplied reaches the header.
        headers={"Content-Disposition": f'attachment; filename="{segment}.zip"'},
    )


@router.delete("/clones/{companion_id}")
async def delete_clone(
    companion_id: str,
    engine: Optional[str] = Query(default=None),
    user: AuthContext = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Permanently delete a stored voice clone from the selected TTS engine.

    Engine-specific (like the other clone ops): the request goes only to the
    named engine, never the fallback chain. An engine whose sidecar has no
    delete route surfaces its upstream 404/405 to the caller. Only the clone's
    owner or an admin can delete it; to anyone else it doesn't exist.
    """
    segment = _companion_segment(companion_id)
    _require_tts()
    base = _tts_base(engine)
    name = _engine_name(engine)

    async with _clone_lock(base, companion_id):
        if not await _may_use_clone(db, user, name, companion_id):
            raise _no_such_clone()
        auth = _clone_auth(base)
        # An engine may match the id against clone names too (Miso does), so a user's id must be one it lists: else
        # a clone of theirs that is gone could stand in for someone else's of that name.
        if not is_admin(user):
            exists = await _clone_exists(base, companion_id)
            if exists is False:
                exists = await _clone_stored(base, companion_id, auth)
            if exists is None:
                raise HTTPException(503, detail="The TTS server can't say whether this clone exists, so nothing was deleted")
            if not exists:
                await voice_owners.clear_owner(db, name, companion_id)
                raise _no_such_clone()
        try:
            async with httpx.AsyncClient(timeout=VOICE_TIMEOUT) as client:
                # nosemgrep: request-url-outbound -- base URL is a configured engine's, looked up by name
                r = await client.delete(f"{base}/clones/{segment}", headers=auth)
                r.raise_for_status()
        except httpx.HTTPError as exc:
            raise _clone_upstream_error(exc)
        try:
            await voice_owners.clear_owner(db, name, companion_id)
        except SQLAlchemyError as exc:  # the clone is gone: a leftover row gives nobody anything
            log.warning("voice: clone %s on %s is deleted, but its owner row is not: %r", companion_id, name, exc)

    log.info("voice: delete engine=%s id=%s", engine or TTS_DEFAULT_ENGINE, companion_id)
    # The clone is gone upstream by now: an empty (204) or non-JSON success body
    # must not turn that into a 500 the caller would retry.
    try:
        return r.json()
    except ValueError:
        return {"deleted": companion_id}


@router.get("/health")
async def voice_health(user: AuthContext = Depends(require_user)):
    """Fan-out health check to Whisper and every configured TTS engine (needs a user: it names them).

    ``engines`` carries each engine's health individually; ``tts`` mirrors the
    default engine for back-compat with older UI code. Overall status is OK when
    Whisper (if configured) is healthy *and* at least one engine in the default
    fallback chain (default → fallback) is reachable. This mirrors the actual
    synth path (``tts_engine_chain``): a request only fails when every engine in
    the chain is down, so a reachable fallback keeps the page healthy even while
    the preferred engine's host is offline. ``serving_engine`` reports which
    chain engine would currently handle a default-routed request.
    """
    results: dict = {
        "whisper": None,
        "tts": None,
        "engines": {},
        "default_engine": TTS_DEFAULT_ENGINE,
        "serving_engine": None,
    }

    async with httpx.AsyncClient(timeout=5) as client:
        if WHISPER_URL:
            try:
                r = await client.get(f"{WHISPER_URL}/health")
                results["whisper"] = r.json() if r.status_code == 200 else {"status": "error", "code": r.status_code}
            except Exception as exc:
                # The exception's text can name hosts and paths: log it, show only its type.
                log.warning("voice health: whisper unreachable: %r", exc)
                results["whisper"] = {"status": "unreachable", "error": type(exc).__name__}
        else:
            results["whisper"] = {"status": "not_configured"}

        for name, url in TTS_ENGINES.items():
            try:
                r = await client.get(f"{url}/health")
                results["engines"][name] = r.json() if r.status_code == 200 else {"status": "error", "code": r.status_code}
            except Exception as exc:
                log.warning("voice health: engine %s unreachable: %r", name, exc)
                results["engines"][name] = {"status": "unreachable", "error": type(exc).__name__}

    def _ok(entry) -> bool:
        return isinstance(entry, dict) and entry.get("status") in ("ok", "not_configured")

    if not TTS_ENGINES:
        results["tts"] = {"status": "not_configured"}
        tts_ok = True
    else:
        results["tts"] = results["engines"].get(TTS_DEFAULT_ENGINE, {"status": "not_configured"})
        # Healthy if any engine in the default routing chain is reachable —
        # a live fallback keeps synthesis working, so the page isn't degraded.
        tts_ok = False
        for name, _base in tts_engine_chain(None):
            if _ok(results["engines"].get(name)):
                tts_ok = True
                results["serving_engine"] = name
                break

    all_ok = _ok(results["whisper"]) and tts_ok

    return JSONResponse(
        status_code=200 if all_ok else 503,
        content={"status": "ok" if all_ok else "degraded", **results},
    )
