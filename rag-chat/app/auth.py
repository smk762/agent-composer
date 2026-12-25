"""Request authentication for rag-chat: resolves the user from a bearer API key, a verified
Cloudflare Access JWT, or the DEV_AUTH_BYPASS dev user (DEV_DEFAULT_USER, or an X-Dev-User
listed in DEV_AUTH_USERS; the bypass is off unless DEV_AUTH_BYPASS=1).

The ``Cf-Access-Authenticated-User-Email`` header is never trusted on its own: anyone who
reaches the origin without passing Cloudflare (a LAN port, another container) can set it.
The identity comes from the ``email`` claim of the Access JWT (``Cf-Access-Jwt-Assertion``
header, else the ``CF_Authorization`` cookie) after checking its signature against
``https://<CF_ACCESS_TEAM_DOMAIN>/cdn-cgi/access/certs``, its ``aud`` (``CF_ACCESS_AUD``),
issuer and expiry. Without both settings, Access identity is refused.
"""

import asyncio
import hashlib
import logging
import secrets
import time
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Any, Optional
from urllib.parse import urlsplit

import jwt
from fastapi import Depends, HTTPException, Request, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import (
    CF_ACCESS_AUD,
    CF_ACCESS_TEAM_DOMAIN,
    DEV_AUTH_BYPASS,
    DEV_AUTH_USERS,
    DEV_DEFAULT_USER,
    RAG_CHAT_ADMIN_USERS,
    UTC,
    ascii_identity,
)
from app.db import get_db
from app.models.orm import ApiKey
from app.models.schemas import AuthContext


def _hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _generate_secret() -> tuple[str, str]:
    prefix = secrets.token_hex(6)
    secret = f"{prefix}.{secrets.token_urlsafe(24)}"
    return prefix, secret


async def issue_api_key(db: AsyncSession, user_id: str, name: Optional[str] = None) -> tuple[ApiKey, str]:
    """Store a new key for ``user_id``; returns the row and the secret, which is not stored."""
    prefix, secret = _generate_secret()
    rec = ApiKey(user_id=user_id, name=name, prefix=prefix, hashed_key=_hash_key(secret))
    db.add(rec)
    await db.commit()
    await db.refresh(rec)
    return rec, secret


async def _api_key_from_token(db: AsyncSession, token: str) -> Optional[ApiKey]:
    if not token:
        return None
    if "." in token:
        prefix = token.split(".", 1)[0]
    else:
        prefix = token[:12]
    hashed = _hash_key(token)
    stmt = (
        select(ApiKey)
        .where(ApiKey.prefix == prefix)
        .where(ApiKey.hashed_key == hashed)
        .where(ApiKey.revoked_at.is_(None))
        .limit(1)
    )
    res = await db.execute(stmt)
    obj = res.scalar_one_or_none()
    if obj and _stale_last_used(obj.last_used_at):
        # Stamped at most once per _LAST_USED_RESOLUTION, so a busy key doesn't turn every
        # authenticated read into a write (and a commit of the caller's session).
        obj.last_used_at = datetime.now(tz=UTC)
        await db.commit()
    return obj


_LAST_USED_RESOLUTION = timedelta(minutes=5)


def _stale_last_used(last: Optional[datetime]) -> bool:
    if last is None:
        return True
    if last.tzinfo is None:  # SQLite hands back naive datetimes
        last = last.replace(tzinfo=UTC)
    return datetime.now(tz=UTC) - last >= _LAST_USED_RESOLUTION


def _get_header(request: Request, name: str) -> Optional[str]:
    return request.headers.get(name) or request.headers.get(name.lower())


log = logging.getLogger("rag-chat.auth")

_CERTS_TIMEOUT_S = 5
_CERTS_RETRY_AFTER_S = 10


class _AccessCertsClient(jwt.PyJWKClient):
    """PyJWKClient that also waits ``_CERTS_RETRY_AFTER_S`` after a failed certs fetch.

    PyJWT fetches while holding one lock per client, and its own cooldown starts only after a
    successful fetch. With the endpoint down, every token with an unknown kid would wait out its
    own timeout, one after another, holding up logins and the shared ``asyncio.to_thread`` pool.
    """

    _failed_at: Optional[float] = None

    def fetch_data(self) -> Any:
        if self._failed_at is not None and time.monotonic() - self._failed_at < _CERTS_RETRY_AFTER_S:
            raise jwt.PyJWKClientConnectionError("the last Access certs fetch failed; not retrying yet")
        try:
            data = super().fetch_data()
        except Exception:
            self._failed_at = time.monotonic()
            raise
        self._failed_at = None
        return data


@lru_cache(maxsize=4)
def _jwks_client(team_domain: str) -> jwt.PyJWKClient:
    # Caches the signing keys and refetches on an unknown kid (key rotation).
    return _AccessCertsClient(
        f"https://{team_domain}/cdn-cgi/access/certs", cache_keys=True, lifespan=3600, timeout=_CERTS_TIMEOUT_S
    )


def verify_access_jwt(token: str, *, team_domain: str, audience: str) -> str:
    """Email from a valid Cloudflare Access JWT; raises ``jwt.PyJWTError`` otherwise."""
    signing_key = _jwks_client(team_domain).get_signing_key_from_jwt(token)
    claims = jwt.decode(
        token,
        signing_key.key,
        algorithms=["RS256"],
        audience=audience,
        issuer=f"https://{team_domain}",
        options={"require": ["exp", "iat", "aud", "iss"]},
        leeway=30,
    )
    email = claims.get("email")
    if not isinstance(email, str) or not email.strip():
        raise jwt.InvalidTokenError("Access token has no email claim")
    return email.strip()


def _refuse_access(detail: str) -> None:
    """A credential that can't be verified is a 401, except under DEV_AUTH_BYPASS, where it is
    ignored (logged) so a stale ``CF_Authorization`` cookie doesn't lock out the dev user."""
    if DEV_AUTH_BYPASS:
        log.info("ignoring unverifiable Cloudflare Access credential (dev bypass): %s", detail)
        return None
    raise HTTPException(401, detail)


async def _access_identity(request: Request) -> Optional[str]:
    """Verified Access email; None when no usable Access credential was sent; 401 on a bad one
    (unless DEV_AUTH_BYPASS, see ``_refuse_access``)."""
    token = _get_header(request, "Cf-Access-Jwt-Assertion") or request.cookies.get("CF_Authorization")
    if not token:
        if _get_header(request, "Cf-Access-Authenticated-User-Email"):
            return _refuse_access("Cloudflare Access email without an Access token")
        return None
    if not (CF_ACCESS_TEAM_DOMAIN and CF_ACCESS_AUD):
        return _refuse_access("Cloudflare Access is not configured (CF_ACCESS_TEAM_DOMAIN, CF_ACCESS_AUD)")
    try:
        # The first call (and a key rotation) fetches the certs over the network.
        return await asyncio.to_thread(
            verify_access_jwt, token, team_domain=CF_ACCESS_TEAM_DOMAIN, audience=CF_ACCESS_AUD
        )
    except jwt.PyJWTError as e:
        log.warning("rejected Cloudflare Access token: %s", e)
        return _refuse_access("Invalid Cloudflare Access token")
    except (OSError, ValueError) as e:
        # A certs fetch PyJWT doesn't wrap (malformed JWKS JSON, a socket error) is still a
        # refusal through the same path, never a bare 500.
        log.warning("could not verify Cloudflare Access token: %s: %s", type(e).__name__, e)
        return _refuse_access("Cloudflare Access token could not be verified")


def warn_if_dev_bypass() -> None:
    """Called at startup: the bypass authenticates anyone who can reach the port."""
    if DEV_AUTH_BYPASS:
        log.warning(
            "DEV_AUTH_BYPASS=1: requests without credentials run as %s%s. Local development only; "
            "never enable it on an instance others can reach.",
            DEV_DEFAULT_USER,
            f" (or X-Dev-User in {sorted(DEV_AUTH_USERS)})" if DEV_AUTH_USERS else "",
        )


def _dev_user(request: Request) -> str:
    """The dev-bypass user: DEV_DEFAULT_USER, or an X-Dev-User listed in DEV_AUTH_USERS. Any other
    X-Dev-User is a 403, so the header can't impersonate an arbitrary user."""
    wanted = (_get_header(request, "X-Dev-User") or "").strip()
    if not wanted or wanted == DEV_DEFAULT_USER:
        return DEV_DEFAULT_USER
    if wanted in DEV_AUTH_USERS:
        return wanted
    raise HTTPException(403, "X-Dev-User is not DEV_DEFAULT_USER or listed in DEV_AUTH_USERS")


API_SESSION_COOKIE = "rag_api_session"
API_SESSION_MAX_AGE_S = 30 * 24 * 3600
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def _request_scheme(request: Request) -> str:
    """The scheme the client used. X-Forwarded-Proto is never read here, since any client can send it:
    uvicorn applies it to the request, and only when the peer is in ``FORWARDED_ALLOW_IPS``."""
    return (request.url.scheme or "http").lower()


def _default_port(scheme: str) -> int:
    return 443 if scheme == "https" else 80


def _host_port(netloc: str, scheme: str) -> tuple[str, int] | None:
    try:
        parsed = urlsplit(f"{scheme}://{netloc}")
        host = (parsed.hostname or "").lower()
        port = parsed.port if parsed.port is not None else _default_port(scheme)
    except ValueError:
        return None
    return (host, port) if host else None


def require_csrf(request: Request) -> None:
    """Defense-in-depth CSRF check for cookie-authenticated or session-mutating browser requests.

    Requires a non-empty ``X-Requested-With`` header (browsers block cross-origin custom headers
    without a CORS preflight) and rejects cross-site ``Sec-Fetch-Site`` or mismatched ``Origin``.
    """
    if not (_get_header(request, "X-Requested-With") or "").strip():
        raise HTTPException(403, "Missing X-Requested-With header for cookie-authenticated request")

    fetch_site = (_get_header(request, "Sec-Fetch-Site") or "").strip().lower()
    if fetch_site and fetch_site not in ("same-origin", "none"):
        raise HTTPException(403, "Cross-site cookie-authenticated request refused")

    origin = (_get_header(request, "Origin") or "").strip()
    if origin:
        try:
            o = urlsplit(origin)
            o_scheme = (o.scheme or "").lower()
            o_host = (o.hostname or "").lower()
            o_port = o.port if o.port is not None else _default_port(o_scheme)
        except ValueError:
            raise HTTPException(403, "Invalid Origin header")
        if (
            o_scheme not in ("http", "https")
            or not o_host
            or o.username is not None
            or o.password is not None
            or o.path
            or o.query
            or o.fragment
        ):
            raise HTTPException(403, "Invalid Origin header")
        req_scheme = _request_scheme(request)
        raw_host = (
            (_get_header(request, "X-Forwarded-Host") or "").split(",", 1)[0].strip()
            or (_get_header(request, "Host") or "").strip()
            or (request.url.netloc or "").strip()
        )
        expected = _host_port(raw_host, req_scheme)
        if not expected or (o_scheme, o_host, o_port) != (req_scheme, expected[0], expected[1]):
            raise HTTPException(403, "Cross-origin cookie-authenticated request refused")


def set_session_cookie(response: Response, request: Request, token: str) -> None:
    """Store an API key in an HttpOnly SameSite=Lax cookie so browser scripts cannot read it."""
    response.set_cookie(
        key=API_SESSION_COOKIE,
        value=token,
        max_age=API_SESSION_MAX_AGE_S,
        path="/",
        httponly=True,
        samesite="lax",
        secure=_request_scheme(request) == "https",
    )


def clear_session_cookie(response: Response, request: Request) -> None:
    """Remove the browser API-key session cookie."""
    response.delete_cookie(
        key=API_SESSION_COOKIE,
        path="/",
        httponly=True,
        samesite="lax",
        secure=_request_scheme(request) == "https",
    )


async def require_user(
    request: Request, db: AsyncSession = Depends(get_db)
) -> AuthContext:
    authz = _get_header(request, "Authorization") or ""
    if authz.lower().startswith("bearer "):
        token = authz.split(" ", 1)[1].strip()
        key = await _api_key_from_token(db, token)
        if not key:
            raise HTTPException(401, "Invalid API key")
        return AuthContext(user_id=key.user_id, via="apikey")

    cookie_token = (request.cookies.get(API_SESSION_COOKIE) or "").strip()
    if cookie_token:
        if request.method.upper() not in _SAFE_METHODS:
            require_csrf(request)
        key = await _api_key_from_token(db, cookie_token)
        if key:
            return AuthContext(user_id=key.user_id, via="apikey")

    email = await _access_identity(request)
    if email:
        # Cloudflare turns the browser's CF_Authorization cookie into the Access header, so either way the
        # browser sent it by itself: a state-changing request needs the same proof as our own cookie.
        if request.method.upper() not in _SAFE_METHODS:
            require_csrf(request)
        return AuthContext(user_id=email, via="access")

    if cookie_token and not DEV_AUTH_BYPASS:
        raise HTTPException(401, "Invalid session cookie")

    if DEV_AUTH_BYPASS:
        return AuthContext(user_id=_dev_user(request), via="dev")

    raise HTTPException(401, "Authentication required")


def is_admin(user: AuthContext) -> bool:
    """Whether ``user`` is in ``RAG_CHAT_ADMIN_USERS`` (empty: nobody). The dev bypass counts as admin: it
    already turns authentication off. Identities are matched as ASCII lowercase; a non-ASCII user id never
    matches, so Unicode look-alikes cannot impersonate an admin."""
    if user.via == "dev":
        return True
    ident = ascii_identity(user.user_id)
    return ident is not None and ident in RAG_CHAT_ADMIN_USERS


async def require_admin(user: AuthContext = Depends(require_user)) -> AuthContext:
    """``require_user``, limited to admins (``is_admin``)."""
    if not is_admin(user):
        raise HTTPException(403, "Admin only: this user is not in RAG_CHAT_ADMIN_USERS")
    return user
