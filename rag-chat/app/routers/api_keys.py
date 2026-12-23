"""API key management routes: list, create (returns the secret once) and revoke the current user's API keys."""

import secrets
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import UTC
from app.db import get_db
from app.auth import (
    API_SESSION_COOKIE,
    _api_key_from_token,
    _hash_key,
    clear_session_cookie,
    issue_api_key,
    require_csrf,
    require_user,
    set_session_cookie,
)
from app.models.orm import ApiKey
from app.models.schemas import ApiKeyCreate, ApiKeyOut, ApiKeySecret, AuthContext

router = APIRouter()


class ApiKeySessionCreate(BaseModel):
    api_key: str = Field(..., min_length=1, max_length=256)


class ApiKeySessionStatus(BaseModel):
    authenticated: bool
    prefix: Optional[str] = None
    user_id: Optional[str] = None


@router.get("/api-keys/session", response_model=ApiKeySessionStatus)
async def get_api_key_session(
    request: Request, response: Response, db: AsyncSession = Depends(get_db)
):
    """Report whether the browser holds a valid HttpOnly API-key session cookie (never returns the key)."""
    response.headers["Cache-Control"] = "no-store"
    response.headers["Vary"] = "Cookie"
    token = (request.cookies.get(API_SESSION_COOKIE) or "").strip()
    if not token:
        return ApiKeySessionStatus(authenticated=False)
    key = await _api_key_from_token(db, token)
    if not key:
        clear_session_cookie(response, request)
        return ApiKeySessionStatus(authenticated=False)
    return ApiKeySessionStatus(authenticated=True, prefix=key.prefix, user_id=key.user_id)


@router.post("/api-keys/session", response_model=ApiKeySessionStatus)
async def create_api_key_session(
    body: ApiKeySessionCreate,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
):
    """Validate an API key and store it in an HttpOnly SameSite=Lax cookie for browser UI requests."""
    response.headers["Cache-Control"] = "no-store"
    require_csrf(request)
    token = (body.api_key or "").strip()
    key = await _api_key_from_token(db, token)
    if not key:
        raise HTTPException(401, "Invalid API key", headers={"Cache-Control": "no-store"})
    set_session_cookie(response, request, token)
    return ApiKeySessionStatus(authenticated=True, prefix=key.prefix, user_id=key.user_id)


@router.delete("/api-keys/session", response_model=ApiKeySessionStatus)
async def delete_api_key_session(request: Request, response: Response):
    """Clear the browser's HttpOnly API-key session cookie."""
    response.headers["Cache-Control"] = "no-store"
    require_csrf(request)
    clear_session_cookie(response, request)
    return ApiKeySessionStatus(authenticated=False)


def _as_out(k: ApiKey) -> ApiKeyOut:
    return ApiKeyOut(
        id=k.id, name=k.name, prefix=k.prefix,
        created_at=k.created_at, last_used_at=k.last_used_at, revoked_at=k.revoked_at,
    )


@router.get("/api-keys", response_model=List[ApiKeyOut])
async def list_api_keys(
    auth: AuthContext = Depends(require_user), db: AsyncSession = Depends(get_db)
):
    stmt = select(ApiKey).where(ApiKey.user_id == auth.user_id).order_by(ApiKey.created_at.desc())
    res = await db.execute(stmt)
    return [_as_out(k) for k in res.scalars().all()]


@router.post("/api-keys", response_model=ApiKeySecret)
async def create_api_key(
    body: ApiKeyCreate,
    auth: AuthContext = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    rec, secret = await issue_api_key(db, auth.user_id, body.name)
    out = _as_out(rec)
    return ApiKeySecret(**out.model_dump(), secret=secret)


@router.delete("/api-keys/{key_id}")
async def revoke_api_key(
    key_id: str,
    request: Request,
    response: Response,
    auth: AuthContext = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(ApiKey).where(ApiKey.id == key_id).where(ApiKey.user_id == auth.user_id)
    res = await db.execute(stmt)
    rec = res.scalar_one_or_none()
    if not rec:
        raise HTTPException(404, "Not found")
    cookie_token = (request.cookies.get(API_SESSION_COOKIE) or "").strip()
    if cookie_token and secrets.compare_digest(_hash_key(cookie_token), rec.hashed_key):
        clear_session_cookie(response, request)
    if rec.revoked_at:
        return {"ok": True, "revoked": True}
    rec.revoked_at = datetime.now(tz=UTC)
    await db.commit()
    return {"ok": True, "revoked": True}
