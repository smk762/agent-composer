"""Image / video generation endpoints."""

import asyncio
import json
import logging
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import require_user
from app.config import (
    GENERATION_UPLOAD_MAX_BYTES,
    INFERENCE_WORKER_CONCURRENCY,
    OOM_WAIT_INTERVAL_SECONDS,
    OOM_WAIT_MAX_SECONDS,
    UTC,
)
from app.db import get_db
from app.inference_retry import InferenceWorkers, RetryableOomError, run_with_oom_wait
from app.metrics import observe_gpu_oom
from app.models.orm import Generation, MediaAsset
from app.models.schemas import (
    AuthContext, GenerationResponse, ImageGenerateRequest,
    MediaAssetOut, VideoGenerateRequest,
)
from app.providers.base import Capability
from app.providers.registry import ProviderRegistry
from app.storage import media_store
from app.uploads import read_upload

log = logging.getLogger("rag-chat.generation")

router = APIRouter(prefix="/api")
_RETRYABLE_OOM_JOB_ERROR = "retryable: CUDA out of memory after waiting for capacity"
_inference_workers = InferenceWorkers(INFERENCE_WORKER_CONCURRENCY)


def _asset_out(a: MediaAsset) -> MediaAssetOut:
    return MediaAssetOut(
        id=a.id, media_type=a.media_type, mime_type=a.mime_type,
        filename=a.filename, url=f"/api/media/{a.id}",
        width=a.width, height=a.height,
        duration_seconds=a.duration_seconds, created_at=a.created_at,
    )


async def _read_upload(upload: UploadFile, field: str, max_bytes: Optional[int] = None) -> bytes:
    """The upload's bytes, read in chunks: past ``max_bytes`` it is a 413 without reading the rest."""
    return await read_upload(upload, field, GENERATION_UPLOAD_MAX_BYTES if max_bytes is None else max_bytes)


async def _store_results(db: AsyncSession, gen: Generation, result, *, user_id: str, media_type: str,
                         record_result: bool = True) -> list:
    """Save the provider's media and mark ``gen`` completed.

    If saving or committing fails, or the task is cancelled first, the files written so far are
    deleted and ``gen`` is marked failed (500), so a generation never stays ``running`` with
    orphaned files. Once the commit has succeeded the media is never deleted: a commit that raises
    (or is interrupted) may still have landed, so its outcome is checked before anything is deleted."""
    gen_id = gen.id  # read before a rollback expires ``gen``
    saved: list[str] = []
    write: Optional[asyncio.Future] = None  # the media write in flight, if any
    commit: Optional[asyncio.Future] = None
    try:
        await asyncio.to_thread(media_store.ensure_dirs)  # blocking on MinIO (first call only)
        assets = []
        for gm in result.media:
            # Record the path before writing, so a write cancelled or failing part-way is cleaned up.
            rel_path = media_store.new_path(user_id=user_id, generation_id=gen.id, filename=gm.filename)
            saved.append(rel_path)
            write = asyncio.ensure_future(media_store.write_bytes(rel_path, gm.data, user_id=user_id))
            await asyncio.shield(write)
            if media_type == "video":
                extra = {"duration_seconds": gm.duration_seconds}
            else:
                extra = {"width": gm.width, "height": gm.height}
            asset = MediaAsset(
                user_id=user_id, generation_id=gen.id,
                media_type=media_type, mime_type=gm.mime_type,
                filename=gm.filename, file_path=rel_path,
                file_size_bytes=len(gm.data), **extra,
            )
            db.add(asset)
            assets.append(asset)

        gen.status = "completed"
        gen.provider_name = result.provider
        gen.completed_at = datetime.now(tz=UTC)
        if record_result:
            gen.result_json = json.dumps({"model": result.model, "count": len(assets)})
        # Shielded: a cancellation must not leave the commit's outcome unknown.
        commit = asyncio.ensure_future(db.commit())
        await asyncio.shield(commit)
    except (Exception, asyncio.CancelledError) as e:
        log.error("generation %s: storing results failed: %r", gen_id, e, exc_info=True)
        error = f"storing results failed: {e!r}"
        # Decided inside the shielded task below: True = the commit landed, None = unknown.
        outcome: dict = {}

        async def cleanup() -> None:
            if commit is not None:
                await asyncio.wait([commit])
                if not commit.cancelled() and commit.exception() is None:
                    outcome["committed"] = True
                    return
                # The commit raised, but the COMMIT may still have reached the database.
                outcome["committed"] = await _commit_landed(db, gen_id)
                if outcome["committed"] is not False:
                    return
            # A rollback that raises (likely when the commit lost the connection) must not skip
            # deleting the files or marking the generation failed.
            try:
                await db.rollback()
            except Exception as rollback_err:
                log.error("generation %s: rollback after the store failure failed: %r",
                          gen_id, rollback_err, exc_info=True)
            if write is not None:
                await asyncio.wait([write])  # a write still running in its thread would outlive the delete
            for rel_path in saved:
                try:
                    await media_store.delete(rel_path, user_id=user_id)
                except Exception as cleanup_err:
                    log.warning("generation %s: could not delete %s: %s", gen_id, rel_path, cleanup_err)
            await _mark_failed_after_store_error(db, gen, gen_id, error)

        # Shielded: a cancellation (client gone, shutdown) must not cut the cleanup short. Wait for
        # it to finish even then, so it never runs on ``db`` after the caller has closed the session.
        cleanup_task = asyncio.ensure_future(cleanup())
        cancelled = isinstance(e, asyncio.CancelledError)
        while not cleanup_task.done():
            try:
                await asyncio.shield(cleanup_task)
            except asyncio.CancelledError:
                if cleanup_task.cancelled():
                    break
                cancelled = True
            except Exception as cleanup_err:
                # The cleanup's own failure is logged; the client still gets this store failure's
                # answer below, and a cancellation seen so far is kept.
                log.error("generation %s: cleanup after the store failure failed: %r",
                          gen_id, cleanup_err, exc_info=True)
                break
        committed = outcome.get("committed", False)
        if committed and not cancelled:
            # The commit landed although it reported an error: return what it stored.
            stored = await _committed_assets(db, gen_id)
            if stored is not None:
                return stored
            raise _completed_but_unreadable(gen_id)
        if committed is None:
            log.error("generation %s: storing results failed (%r) and whether the commit landed is "
                      "unknown; its media is kept", gen_id, e)
        if isinstance(e, asyncio.CancelledError):
            raise
        if cancelled:
            raise asyncio.CancelledError()
        raise HTTPException(500, f"Generation succeeded but storing its results failed (generation {gen_id}); see server logs")
    # Committed: the assets and the completed generation are stored, so a failure from here on
    # must not delete their media or mark the generation failed.
    try:
        for a in assets:
            await db.refresh(a)
    except Exception as refresh_err:
        log.error("generation %s: committed, but its assets could not be refreshed: %r",
                  gen_id, refresh_err, exc_info=True)
        raise _completed_but_unreadable(gen_id)
    return assets


def _completed_but_unreadable(gen_id: str) -> HTTPException:
    """A generation that is stored (completed, media kept) but couldn't be read back: say so,
    so the client fetches it later instead of generating (and paying for) it again."""
    return HTTPException(
        503,
        f"Generation {gen_id} completed and its media is stored, but it could not be read back; "
        f"fetch it from /api/generations/{gen_id} instead of generating again",
        headers={"Retry-After": "5"},
    )


async def _commit_landed(db: AsyncSession, gen_id: str) -> Optional[bool]:
    """Whether the commit that marked ``gen_id`` completed reached the database, read on a fresh
    session; None if that can't be told (the database is unreachable)."""
    try:
        async with AsyncSession(db.bind) as fresh:
            status = (await fresh.execute(
                select(Generation.status).where(Generation.id == gen_id))).scalar_one_or_none()
    except Exception as check_err:
        log.error("generation %s: could not check whether the commit landed: %r", gen_id, check_err)
        return None
    return status == "completed"


async def _committed_assets(db: AsyncSession, gen_id: str) -> Optional[list]:
    """The stored assets of ``gen_id``, read on a fresh session, or None if they can't be read."""
    try:
        async with AsyncSession(db.bind, expire_on_commit=False) as fresh:
            return list((await fresh.execute(
                select(MediaAsset).where(MediaAsset.generation_id == gen_id)
                .order_by(MediaAsset.created_at))).scalars().all())
    except Exception as read_err:
        log.error("generation %s: committed, but its assets could not be read back: %r", gen_id, read_err)
        return None


async def _mark_failed_after_store_error(db: AsyncSession, gen: Generation, gen_id: str, error: str) -> None:
    """Best-effort: record ``gen`` as failed. If the session can't commit (the failure that got
    us here may have been the connection itself), retry once on a fresh session; never raise,
    so the caller's HTTPException is what the client sees."""
    now = datetime.now(tz=UTC)
    gen.status = "failed"
    gen.error_message = error
    gen.completed_at = now
    try:
        await db.commit()
        return
    except Exception as commit_err:
        log.error("generation %s: could not record the failure: %s", gen_id, commit_err)
        try:
            await db.rollback()
        except Exception as rollback_err:
            log.warning("generation %s: rollback failed: %s", gen_id, rollback_err)
    # Release this session's connection (and any row lock its failed transaction still holds)
    # before the retry, or the retry's UPDATE could wait on it forever.
    try:
        await db.close()
    except Exception as close_err:
        log.warning("generation %s: closing the failed session failed: %s", gen_id, close_err)
    try:
        async with AsyncSession(db.bind) as fresh:
            if fresh.bind.dialect.name == "postgresql":  # best-effort: fail fast rather than wait
                await fresh.execute(text("SET LOCAL lock_timeout = '5s'"))
            await fresh.execute(
                update(Generation).where(Generation.id == gen_id)
                .values(status="failed", error_message=error, completed_at=now)
            )
            await fresh.commit()
    except Exception as retry_err:
        log.error("generation %s: still could not record the failure; it stays running: %s", gen_id, retry_err)


async def _run_inference_with_oom_retry(operation, *, metric_operation: str):
    return await _inference_workers.run(
        lambda: run_with_oom_wait(
            operation,
            on_oom=lambda: observe_gpu_oom(operation=metric_operation),
            interval_s=OOM_WAIT_INTERVAL_SECONDS,
            max_wait_s=OOM_WAIT_MAX_SECONDS,
        )
    )


async def _fail(db: AsyncSession, gen: Generation, error_message: str) -> None:
    gen.status = "failed"
    gen.error_message = error_message
    gen.completed_at = datetime.now(tz=UTC)
    await db.commit()


async def _provider_error(db: AsyncSession, gen: Generation, e: Exception, *, what: str) -> HTTPException:
    """Mark ``gen`` failed after a provider error. The exception (which may carry upstream URLs,
    hosts or request details) goes to the server log only; the client gets the generation id."""
    gen_id = gen.id
    log.error("%s %s failed: %s", what, gen_id, e, exc_info=True)
    await _fail(db, gen, "provider error (details in server logs)")
    return HTTPException(502, f"{what} failed (generation {gen_id}); see server logs")


async def _lookup_provider(db: AsyncSession, gen: Generation, lookup, *, what: str):
    """Resolve the provider; only the registry's own "not configured" LookupError is a 400 with
    its message (a KeyError raised during inference must not land there)."""
    try:
        return await lookup()
    except (KeyError, IndexError) as e:  # LookupError subclasses: a bug or bad data, not "not configured"
        raise await _provider_error(db, gen, e, what=what)
    except LookupError as e:
        await _fail(db, gen, str(e))
        raise HTTPException(400, str(e))
    except Exception as e:
        raise await _provider_error(db, gen, e, what=what)


async def _run_provider(db: AsyncSession, gen: Generation, operation, *, metric_operation: str, what: str):
    try:
        return await _run_inference_with_oom_retry(operation, metric_operation=metric_operation)
    except RetryableOomError as e:
        await _fail(db, gen, _RETRYABLE_OOM_JOB_ERROR)
        raise HTTPException(503, str(e))  # info-leak: RetryableOomError only carries the fixed _OOM_MESSAGE
    except Exception as e:
        raise await _provider_error(db, gen, e, what=what)


# ---- Image generation ----

@router.post("/generate/image", response_model=GenerationResponse)
async def generate_image(
    req: ImageGenerateRequest,
    auth: AuthContext = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Generate image(s) from a text prompt."""
    gen = Generation(
        user_id=auth.user_id,
        provider_name=req.provider or "auto",
        capability=Capability.IMAGE_GENERATE.value,
        status="running",
        request_params_json=req.model_dump_json(),
    )
    db.add(gen)
    await db.commit()
    await db.refresh(gen)

    provider = await _lookup_provider(
        db, gen, lambda: ProviderRegistry.get_image_provider(db, auth.user_id, req.provider),
        what="Generation",
    )
    result = await _run_provider(
        db, gen,
        lambda: provider.generate_image(
            req.prompt,
            negative_prompt=req.negative_prompt,
            model=req.model,
            size=req.size,
            n=req.n,
            style=req.style,
        ),
        metric_operation="image_generate", what="Generation",
    )

    assets = await _store_results(db, gen, result, user_id=auth.user_id, media_type="image")

    return GenerationResponse(
        id=gen.id, status="completed",
        media=[_asset_out(a) for a in assets],
        provider=result.provider, model=result.model,
    )


# ---- Image editing / inpainting ----

@router.post("/edit/image", response_model=GenerationResponse)
async def edit_image(
    prompt: str = Form(...),
    image: UploadFile = File(...),
    mask: Optional[UploadFile] = File(None),
    provider: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    size: Optional[str] = Form(None),
    auth: AuthContext = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Edit an image (inpainting / search-and-replace)."""
    image_bytes = await _read_upload(image, "image")
    mask_bytes = await _read_upload(mask, "mask") if mask else None

    gen = Generation(
        user_id=auth.user_id,
        provider_name=provider or "auto",
        capability=Capability.IMAGE_EDIT.value,
        status="running",
        request_params_json=json.dumps({"prompt": prompt, "provider": provider, "model": model}),
    )
    db.add(gen)
    await db.commit()
    await db.refresh(gen)

    async def _edit_provider():
        from app.providers.base import ImageProvider
        p = await ProviderRegistry.get_provider(db, auth.user_id, Capability.IMAGE_EDIT, provider)
        assert isinstance(p, ImageProvider)
        return p

    prov = await _lookup_provider(db, gen, _edit_provider, what="Edit")
    result = await _run_provider(
        db, gen,
        lambda: prov.edit_image(prompt, image_bytes, mask=mask_bytes, model=model, size=size),
        metric_operation="image_edit", what="Edit",
    )

    assets = await _store_results(db, gen, result, user_id=auth.user_id, media_type="image",
                                  record_result=False)

    return GenerationResponse(
        id=gen.id, status="completed",
        media=[_asset_out(a) for a in assets],
        provider=result.provider, model=result.model,
    )


# ---- Video generation ----

@router.post("/generate/video", response_model=GenerationResponse)
async def generate_video(
    prompt: str = Form(...),
    image: Optional[UploadFile] = File(None),
    provider: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    duration: Optional[float] = Form(None),
    aspect_ratio: Optional[str] = Form(None),
    auth: AuthContext = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Generate a video from a text prompt (optionally with a first-frame image)."""
    image_bytes = await _read_upload(image, "image") if image else None

    gen = Generation(
        user_id=auth.user_id,
        provider_name=provider or "auto",
        capability=Capability.VIDEO_GENERATE.value,
        status="running",
        request_params_json=json.dumps({
            "prompt": prompt, "provider": provider, "model": model,
            "duration": duration, "aspect_ratio": aspect_ratio,
        }),
    )
    db.add(gen)
    await db.commit()
    await db.refresh(gen)

    prov = await _lookup_provider(
        db, gen, lambda: ProviderRegistry.get_video_provider(db, auth.user_id, provider),
        what="Video generation",
    )
    result = await _run_provider(
        db, gen,
        lambda: prov.generate_video(
            prompt, image=image_bytes, model=model,
            duration=duration, aspect_ratio=aspect_ratio,
        ),
        metric_operation="video_generate", what="Video generation",
    )

    assets = await _store_results(db, gen, result, user_id=auth.user_id, media_type="video")

    return GenerationResponse(
        id=gen.id, status="completed",
        media=[_asset_out(a) for a in assets],
        provider=result.provider, model=result.model,
    )
