"""rag-chat FastAPI application: registers ORM models and providers, adds metrics middleware, and mounts all API and UI routers."""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from app.db import Base, SessionLocal, engine  # noqa: F401 – ensure Base is loaded
import app.models.orm  # noqa: F401 – register all ORM models with Base.metadata
import app.providers  # noqa: F401 – auto-register all provider adapters
from app.auth import require_user
from app.gpu_lease import OllamaLeaseUnavailable, PriorityMiddleware
from app.metrics import MetricsMiddleware, metrics_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    from app import auth, retrieval
    from app.config import refuse_dev_bypass_on_lan_bind
    from app.providers._crypto import check_provider_encryption
    from app.providers.reencrypt_keys import report_unencrypted_keys

    refuse_dev_bypass_on_lan_bind()
    auth.warn_if_dev_bypass()
    voice.warn_unsent_echo_tokens()
    # Raises if PROVIDER_ENCRYPTION_KEY is set but unusable; logs if provider keys can't be saved.
    check_provider_encryption()

    # Check the RAG collection's embedder in the background: never block startup on Qdrant.
    async def check():
        try:
            status = await retrieval.embedder_status(force=True)
            error = status.get("error")
        except Exception as exc:  # a search or chat that needs the collection reports it again
            error = repr(exc)
        if error:
            logging.getLogger("rag-chat").warning("startup embedder check skipped: %s", error)

    async def check_stored_keys():
        try:
            async with SessionLocal() as db:
                await report_unencrypted_keys(db)
        except Exception as exc:  # a database that is down is reported by the requests that need it
            logging.getLogger("rag-chat").warning("startup provider key check skipped: %r", exc)

    tasks = [asyncio.create_task(check()), asyncio.create_task(check_stored_keys())]
    yield
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)  # cancelled only once each has unwound


app = FastAPI(title="RAG Chat API", lifespan=lifespan)
app.add_middleware(MetricsMiddleware)
app.add_middleware(PriorityMiddleware)


@app.exception_handler(OllamaLeaseUnavailable)
async def _no_gpu_lease(_: Request, exc: OllamaLeaseUnavailable) -> JSONResponse:
    """The GPU broker refused or queued past the timeout: busy, not broken (and not an OOM)."""
    headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
    return JSONResponse(status_code=503, content={"detail": exc.detail}, headers=headers)

from app.routers import chat, api_keys, ui, generation, media, providers as providers_router, pipeline, repair, runtime, guard, voice, search  # noqa: E402

app.include_router(chat.router)
app.include_router(api_keys.router)
app.include_router(ui.router)
app.include_router(generation.router)
app.include_router(media.router)
app.include_router(providers_router.router)
app.include_router(pipeline.router)
app.include_router(repair.router)
app.include_router(runtime.router)
app.include_router(guard.router)
app.include_router(voice.router)
app.include_router(search.router)
app.include_router(metrics_router, dependencies=[Depends(require_user)])
