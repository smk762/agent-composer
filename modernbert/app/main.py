"""FastAPI entrypoint for the ModernBERT sidecar: health, model status/load/evict/unload,
label CRUD, /classify and /embed endpoints backed by the lazily loaded ModelManager.
"""

import hmac
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

import torch
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException

from .classifier import Classifier
from .model import ModelManager, ModelState, ModelUnavailableError
from .schemas import (ClassifyRequest, ClassifyResponse, EmbedRequest,
                      EmbedResponse, LabelUpdate, ModelStatus)

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

manager = ModelManager()
classifier = Classifier(manager)


def _env_flag(name: str, default: str = "0") -> bool:
    """Boolean env var: 1/true/yes/on (any case) is on; anything else is off."""
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.environ.get("ARGUS_ADMIN_TOKEN", "").strip():
        if _env_flag("ARGUS_ADMIN_OPEN"):
            logger.warning("ARGUS_ADMIN_TOKEN is unset and ARGUS_ADMIN_OPEN=1: /admin/* is open")
        else:
            logger.warning("ARGUS_ADMIN_TOKEN is unset: /admin/* answers 503")
    if _env_flag("MODERNBERT_PRELOAD"):
        try:
            async with manager.use():
                await classifier._embed_labels()
            logger.info("Preload complete")
        except Exception as exc:
            logger.warning("Preload failed (%s) — will load on first request", exc)
    yield
    await manager.unload()


app = FastAPI(title="ModernBERT Classifier", lifespan=lifespan)


def _require_admin(authorization: Optional[str] = Header(default=None)) -> None:
    """``Authorization: Bearer <ARGUS_ADMIN_TOKEN>`` on /admin/* and /model/{load,evict,unload}
    (rag-chat's pipeline proxy sends it). Fails closed: with no
    token set they answer 503, unless ARGUS_ADMIN_OPEN=1 (local dev)."""
    token = os.environ.get("ARGUS_ADMIN_TOKEN", "").strip()
    if not token:
        if _env_flag("ARGUS_ADMIN_OPEN"):
            return
        raise HTTPException(status_code=503, detail="ARGUS_ADMIN_TOKEN is unset; admin routes are disabled")
    if not hmac.compare_digest((authorization or "").encode(), f"Bearer {token}".encode()):
        raise HTTPException(status_code=401, detail="admin token required")


def _resident_gpu() -> dict:
    """``gpu`` block of the argus-iris resident contract (lens-shaped)."""
    free = None
    try:
        # Only with a context already open: creating one would cost VRAM itself.
        if torch.cuda.is_initialized():
            free = int(torch.cuda.mem_get_info()[0] / 1024**2)
    except Exception:  # noqa: S110 best-effort /health probe: free stays None (unknown)
        pass
    return {
        "loaded": manager.state in (ModelState.CPU, ModelState.GPU),
        "model_state": manager.state,
        "device": manager.current_device(),
        "idle_s": _idle_s(),
        "free_vram_mb": free,
    }


def _idle_s() -> Optional[float]:
    """Seconds since inference last finished; None while busy or never used."""
    last_used = manager._last_used
    if not last_used or manager._in_use:
        return None
    return round(time.time() - last_used, 1)


@app.get("/health")
async def health():
    # Always 200; callers inspect model_state to know if inference is ready.
    return {
        "status": "ok",
        "model_state": manager.state,
        "busy": manager._in_use > 0,
        "idle_s": _idle_s(),
        "error": manager.error,
        "gpu": _resident_gpu(),
    }


@app.get("/model/status", response_model=ModelStatus)
async def model_status():
    return ModelStatus(
        state=manager.state,
        model_id=manager.model_id,
        device=manager.current_device(),
        last_used=manager._last_used or None,
        keep_alive_gpu=manager.keep_alive_gpu,
        keep_alive_cpu=manager.keep_alive_cpu,
        labels=classifier.labels,
        task=manager.task,
        error=manager.error,
        gpu_capable=manager.effective_device() == "cuda",
        configured_device=manager._target_device,
    )


@app.post("/model/load", dependencies=[Depends(_require_admin)])
async def load_model():
    await manager.ensure_ready()
    return {"state": manager.state, "device": manager.current_device()}


@app.post("/model/evict", dependencies=[Depends(_require_admin)])
async def evict_model():
    """GPU → CPU without full unload."""
    await manager.evict()
    return {"state": manager.state}


@app.post("/model/unload", dependencies=[Depends(_require_admin)])
async def unload_model():
    """Full unload — frees VRAM and RAM."""
    await manager.unload()
    return {"state": manager.state}


# argus-iris resident contract: the same lifecycle under the /admin/* names the
# other sidecars use, gated by ARGUS_ADMIN_TOKEN (503 when unset, unless
# ARGUS_ADMIN_OPEN=1). /model/{load,evict,unload} is rag-chat's path to the same
# lifecycle, behind the same token.

@app.post("/admin/wake", dependencies=[Depends(_require_admin)])
async def admin_wake():
    await manager.ensure_ready()
    return {"status": "ready", "model_state": manager.state, "gpu": _resident_gpu()}


@app.post("/admin/evict", dependencies=[Depends(_require_admin)])
async def admin_evict():
    """GPU → CPU (waits for in-flight inference)."""
    await manager.evict()
    return {"status": "evicted", "model_state": manager.state, "gpu": _resident_gpu()}


@app.post("/admin/unload", dependencies=[Depends(_require_admin)])
async def admin_unload():
    """Full unload (waits for in-flight inference); reloads on the next request."""
    was_loaded = manager.state in (ModelState.CPU, ModelState.GPU)
    await manager.unload()
    return {"status": "unloaded", "unloaded": was_loaded, "model_state": manager.state, "gpu": _resident_gpu()}


@app.get("/labels")
async def get_labels():
    return {"labels": classifier.labels}


@app.put("/labels")
async def update_labels(body: LabelUpdate):
    """Hot-swap the label set; re-embeds prototypes if model is resident."""
    await classifier.update_labels(body.labels)
    return {
        "labels": classifier.labels,
        "embeddings_ready": classifier._label_embeddings is not None,
    }


def _is_unavailable(exc: BaseException) -> bool:
    """Model can't serve right now (load/move failed, CUDA OOM): a 503 the caller may retry."""
    oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", ())
    return isinstance(exc, ModelUnavailableError) or (bool(oom) and isinstance(exc, oom))


async def _run_inference(what: str, call):
    # Only model-unavailable conditions are a 503, with a generic detail (the exception text
    # can carry model paths or CUDA internals; it goes to the log). Anything else, a bug
    # included, propagates: FastAPI logs it and answers a plain 500.
    try:
        return await call()
    except HTTPException:
        raise
    except Exception as exc:
        if not _is_unavailable(exc):
            raise
        logger.warning("%s: model unavailable", what, exc_info=True)
        raise HTTPException(status_code=503, detail="model unavailable") from exc


@app.post("/classify", response_model=ClassifyResponse)
async def classify(req: ClassifyRequest):
    return await _run_inference("classify", lambda: classifier.classify(req))


@app.post("/embed", response_model=EmbedResponse)
async def embed(req: EmbedRequest):
    return await _run_inference("embed", lambda: classifier.embed(req))


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=7998, reload=False)
