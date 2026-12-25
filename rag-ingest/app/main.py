"""rag-ingest FastAPI application: signed document ingestion API.

POST /ingest verifies the HMAC-SHA256 signature (X-Timestamp/X-Nonce/X-Signature,
INGEST_SHARED_SECRET) with replay protection via a SQLite or Redis nonce store,
optionally decrypts a Fernet envelope, then chunks, embeds and upserts the docs into
Qdrant. Also serves /health and Prometheus metrics. There is no browser ingest form: signing needs
the shared secret, which never belongs in a page.
"""

import base64
import hashlib
import hmac
import json
import logging
import math
import os
import time
from collections import Counter
from contextlib import asynccontextmanager
from typing import Any, Dict, Literal, Optional

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.gpu_lease import OllamaLeaseUnavailable, PriorityMiddleware
from app.inference_retry import RetryableOomError
from app.ingest_pipeline import (
    QDRANT_COLLECTION, QDRANT_COLLECTION_CODE, EmbedderMismatchError, IngestRequestError, allowed_collections, delete_docs,
    ensure_collections_on_startup, ingest_docs,
)
from app.metrics import MetricsMiddleware, metrics_router
from app.nonce_store import (
    NonceStore,
    NonceStoreConfig,
    RedisNonceStore,
    RedisNonceStoreConfig,
)

log = logging.getLogger("rag-ingest")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Provision the Qdrant collection(s) on launch if missing. Best-effort:
    # never block startup if the embedding backend or Qdrant isn't ready yet —
    # the ingest path lazily creates them on first upsert as a fallback.
    try:
        await ensure_collections_on_startup()
    except Exception as e:
        log.warning("startup qdrant collection ensure skipped: %s", e)
    yield


app = FastAPI(title="RAG Ingestion API", lifespan=lifespan)
app.add_middleware(MetricsMiddleware)
app.add_middleware(PriorityMiddleware)
app.include_router(metrics_router)

SHARED_SECRET = os.environ.get("INGEST_SHARED_SECRET", "")
REQUIRE_ENCRYPTION = os.environ.get("INGEST_REQUIRE_ENCRYPTION", "0") == "1"
NONCE_DB_PATH = os.environ.get("INGEST_NONCE_DB", "/data/nonces.db")
NONCE_STORE_BACKEND = os.environ.get("INGEST_NONCE_STORE", "sqlite").strip().lower()
INGEST_REDIS_URL = os.environ.get("INGEST_REDIS_URL", "").strip()
INGEST_NONCE_KEY_PREFIX = os.environ.get("INGEST_NONCE_KEY_PREFIX", "ingest:nonce:")
NONCE_ALLOW_SQLITE_FALLBACK = os.environ.get("INGEST_NONCE_ALLOW_SQLITE_FALLBACK", "0") == "1"
MAX_SKEW_S = int(os.environ.get("INGEST_MAX_SKEW_S", "300"))
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")

# 128 bits as hex (`openssl rand -hex 16`). A captured signature lets anyone test guesses offline, and
# whoever finds the secret can sign writes to Qdrant.
MIN_SECRET_LEN = 32
MIN_SECRET_DISTINCT_CHARS = 10
MIN_SECRET_ENTROPY_BITS = 96.0


def _secret_entropy_bits(value: str) -> float:
    """Total Shannon entropy (bits) across *value*."""
    counts = Counter(value)
    n = len(value)
    return -sum((c / n) * math.log2(c / n) for c in counts.values()) * n


def _check_secret(secret: str) -> None:
    """Refuse to start with no secret, a short one, or a low-entropy secret."""
    cleaned = secret.strip()
    if not cleaned:
        raise RuntimeError("INGEST_SHARED_SECRET is required")
    if len(cleaned) < MIN_SECRET_LEN:
        raise RuntimeError(f"INGEST_SHARED_SECRET must be at least {MIN_SECRET_LEN} characters")
    if (
        len(set(cleaned)) < MIN_SECRET_DISTINCT_CHARS
        or _secret_entropy_bits(cleaned) < MIN_SECRET_ENTROPY_BITS
    ):
        raise RuntimeError(
            "INGEST_SHARED_SECRET has too little entropy (generate a random secret, e.g. `openssl rand -hex 32`)"
        )


_check_secret(SHARED_SECRET)

_NONCE_TTL_S = max(600, MAX_SKEW_S + 120)


def _redacted(url: str) -> str:
    """Strip the password from a redis URL for safe logging.

    The query string is always dropped: redis-py also reads ``?password=`` from it."""
    try:
        from urllib.parse import urlsplit, urlunsplit

        parts = urlsplit(url)
        if "@" in url and "@" not in parts.netloc:
            # An unescaped '/', '?' or '#' in the password ends the netloc early, so part of
            # the password (and the '@') lands in the path, query or fragment: fail closed.
            return "<redacted redis url>"
        if parts.query and not parts.password:
            return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
        if parts.password:
            netloc = parts.hostname or ""
            if parts.username:
                netloc = f"{parts.username}:***@{netloc}"
            else:
                netloc = f":***@{netloc}"
            if parts.port:
                netloc = f"{netloc}:{parts.port}"
            return urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    except Exception:
        # Fail closed: a malformed URL (e.g. a bad port) may still carry a password.
        return "<redacted redis url>"
    return url


class _UnavailableNonceStore:
    """Fail-closed stand-in when INGEST_NONCE_STORE=redis cannot even construct a client.

    ``ping`` and ``claim_or_reject`` raise, so /health and signed requests fail closed
    with 503 instead of the process dying at import. Unlike a constructed client whose
    ping failed, this one cannot recover without a restart.
    """

    def __init__(self, reason: BaseException) -> None:
        # Empty messages still name the type, so the 503 log is never a bare "unavailable:".
        self._reason = str(reason) or type(reason).__name__

    def ping(self) -> None:
        raise RuntimeError(f"Redis nonce store unavailable: {self._reason}")

    def claim_or_reject(self, nonce: str, ts: int) -> None:
        raise RuntimeError(f"Redis nonce store unavailable: {self._reason}")

    def close(self) -> None:
        return None


def _build_nonce_store():
    """Select the nonce backend.

    INGEST_NONCE_STORE=redis is a choice of a *shared* store (several replicas must see
    each other's nonces), so an unreachable Redis at startup fails closed: the Redis store
    is kept, the process still starts, /health answers 503 and every signed request is
    refused with 503 until Redis answers. It recovers on its own, without a restart.
    INGEST_NONCE_ALLOW_SQLITE_FALLBACK=1 restores the old downgrade to this node's SQLite
    store, which is only safe with a single replica; it is logged as an error and
    reported as ``sqlite-fallback`` in /health."""
    sqlite_cfg = NonceStoreConfig(db_path=NONCE_DB_PATH, nonce_ttl_s=_NONCE_TTL_S)

    if NONCE_STORE_BACKEND != "redis":
        return NonceStore(sqlite_cfg), "sqlite"

    if not INGEST_REDIS_URL:
        raise RuntimeError("INGEST_REDIS_URL is required when INGEST_NONCE_STORE=redis")

    store = None
    try:
        store = RedisNonceStore(
            RedisNonceStoreConfig(
                redis_url=INGEST_REDIS_URL,
                nonce_ttl_s=_NONCE_TTL_S,
                key_prefix=INGEST_NONCE_KEY_PREFIX,
            )
        )
        store.ping()
        log.info("nonce store: redis @ %s", _redacted(INGEST_REDIS_URL))
        return store, "redis"
    except Exception as e:
        if NONCE_ALLOW_SQLITE_FALLBACK:
            if store is not None:
                try:
                    store.close()  # dropped for sqlite: don't keep its client and pool for the process's life
                except Exception as close_err:
                    log.debug("ignored redis store close failure during sqlite fallback: %s", close_err)
            log.error(
                "nonce store: redis initialization/ping failed (%s); INGEST_NONCE_ALLOW_SQLITE_FALLBACK=1, so replay "
                "protection is DOWNGRADED to this node's sqlite at %s (not shared between replicas) "
                "until a restart",
                e,
                NONCE_DB_PATH,
            )
            return NonceStore(sqlite_cfg), "sqlite-fallback"
        log.error(
            "nonce store: redis @ %s initialization/ping failed (%s); signed requests are refused (503) until it "
            "answers. Set INGEST_NONCE_ALLOW_SQLITE_FALLBACK=1 to fall back to node-local sqlite instead.",
            _redacted(INGEST_REDIS_URL),
            e,
        )
        if store is not None:
            # Client exists: keep it so a later ping can succeed without a restart.
            return store, "redis"
        # Nothing to retry against. A distinct label so /health is not mistaken for a
        # recoverable Redis client (that case stays "redis").
        return _UnavailableNonceStore(e), "redis-unavailable"


_nonce_store, NONCE_BACKEND = _build_nonce_store()

def _hmac_key() -> bytes:
    return hashlib.sha256(SHARED_SECRET.encode("utf-8")).digest()

def sign_body(ts: str, nonce: str, body_bytes: bytes) -> str:
    body_hash = hashlib.sha256(body_bytes).hexdigest().encode("ascii")
    msg = ts.encode("ascii") + b"." + nonce.encode("ascii") + b"." + body_hash
    return hmac.new(_hmac_key(), msg, hashlib.sha256).hexdigest()

def verify_signature(ts: str, nonce: str, signature: str, body_bytes: bytes, max_skew_s: int = MAX_SKEW_S) -> None:
    try:
        ts_i = int(ts)
    except ValueError:
        raise HTTPException(401, "Invalid X-Timestamp")

    now = int(time.time())
    if abs(now - ts_i) > max_skew_s:
        raise HTTPException(401, "Request timestamp outside allowed window")

    try:
        expected = sign_body(ts, nonce, body_bytes)
    except UnicodeEncodeError:
        # Headers arrive latin-1 decoded, and int() reads a timestamp with a non-ASCII space around it.
        # Only ASCII is ever signed, so such an X-Timestamp or X-Nonce has no valid signature: a 401, not a 500.
        raise HTTPException(401, "Invalid signature")
    # Compare bytes: compare_digest raises TypeError on a str with non-ASCII characters, and
    # headers arrive latin-1 decoded, so a crafted X-Signature would be a 500 instead of a 401.
    if not hmac.compare_digest(expected.encode("ascii"), signature.encode("utf-8", "surrogateescape")):
        raise HTTPException(401, "Invalid signature")

    # Replay protection: persist nonces and reject repeats.
    try:
        _nonce_store.claim_or_reject(nonce=nonce, ts=ts_i)
    except ValueError:
        raise HTTPException(401, "Replay detected (nonce already used)")
    except Exception as e:
        # Fail closed: a request whose nonce can't be recorded is never processed.
        log.error("nonce store (%s) unavailable: %s", NONCE_BACKEND, e)
        raise HTTPException(503, "Replay-protection store unavailable", headers={"Retry-After": "5"})

# Domain-separation label for the envelope key: the Fernet key is HKDF-derived from
# INGEST_SHARED_SECRET, never the same bytes as the HMAC signing key (sha256(secret)).
ENVELOPE_KDF_INFO = b"rag-ingest/envelope-fernet/v1"


def envelope_key(secret: str) -> bytes:
    """The Fernet key for /ingest envelopes: HKDF-SHA256(secret, info=ENVELOPE_KDF_INFO), b64."""
    hkdf = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=ENVELOPE_KDF_INFO)
    return base64.urlsafe_b64encode(hkdf.derive(secret.encode("utf-8")))


_FERNET = Fernet(envelope_key(SHARED_SECRET))


def _fernet() -> Fernet:
    return _FERNET


def _open_envelope(token: Any) -> Any:
    """Decrypt a Fernet envelope. A token older than the signed-timestamp window is refused,
    so a captured envelope can't be re-signed and replayed later. Only a bad token or bad
    JSON is the client's fault (400); anything else surfaces as a server error."""
    if not isinstance(token, str):
        raise HTTPException(400, "Invalid encrypted envelope")
    fernet = _fernet()  # outside the try: a key error is the server's, whatever its type
    try:
        plaintext = fernet.decrypt(token.encode("utf-8"), ttl=MAX_SKEW_S)
        return json.loads(plaintext.decode("utf-8"))
    # ValueError covers JSON and UTF-8 decode errors; RecursionError is JSON nested too deep to read.
    except (InvalidToken, ValueError, RecursionError):
        raise HTTPException(400, "Invalid encrypted envelope")

class IngestDoc(BaseModel):
    docs: list[Dict[str, Any]] = Field(
        ...,
        description=(
            "List of documents to index. Each doc accepts:\n"
            "- text/content/page_content/body (one of): the document text\n"
            "- id, doc_id, title, url, source: standard metadata\n"
            "Code-audit profile (RETRIEVAL_PROFILE=code) additionally accepts:\n"
            "- kind: 'code' | 'text' (forces routing; otherwise inferred from path)\n"
            "- path: repo-relative file path (drives language detection)\n"
            "- language: tree-sitter language id (overrides path-based inference)\n"
            "- repo: repository identifier\n"
            "- commit_sha: commit hash for provenance"
        ),
    )
    source: Optional[str] = Field(None, description="Source identifier (e.g. 'grocy', 'growdb')")
    tags: Optional[list[str]] = Field(default_factory=list)
    collection: Optional[str] = Field(
        None,
        description=(
            "Text collection to write to instead of QDRANT_COLLECTION. Must be the default or listed "
            "in INGEST_ALLOWED_COLLECTIONS; anything else is refused (400), never redirected. "
            "Code docs always go to QDRANT_COLLECTION_CODE."
        ),
    )

@app.get("/health")
def health():
    body: Dict[str, Any] = {"ok": True, "nonce_store": NONCE_BACKEND}
    ping = getattr(_nonce_store, "ping", None)
    if isinstance(_nonce_store, (RedisNonceStore, _UnavailableNonceStore)) and callable(ping):
        try:
            ping()
        except Exception:
            # Not ready: every signed request would be refused, so keep it out of rotation.
            return JSONResponse({**body, "ok": False, "nonce_store_reachable": False}, status_code=503)
    return body


async def _signed_json(request: Request, x_timestamp: str, x_nonce: str, x_signature: str) -> Dict[str, Any]:
    """Verify the HMAC signature and nonce, then return the JSON body (decrypting an envelope)."""
    body = await request.body()
    verify_signature(x_timestamp, x_nonce, x_signature, body)

    try:
        payload_json = json.loads(body.decode("utf-8"))
    except Exception:
        raise HTTPException(400, "Body must be JSON")
    if not isinstance(payload_json, dict):
        raise HTTPException(400, "Body must be a JSON object")

    # Parse body (either plaintext JSON or encrypted envelope)
    if REQUIRE_ENCRYPTION:
        if "token" not in payload_json:
            raise HTTPException(400, "Encryption required: body must be an envelope with {token}")
        data = _open_envelope(payload_json["token"])
    elif isinstance(payload_json.get("token"), str):
        # Encryption is opt-in: decrypt an envelope when one is sent, else accept plaintext.
        data = _open_envelope(payload_json["token"])
    else:
        data = payload_json

    if not isinstance(data, dict):
        raise HTTPException(400, "Encrypted envelope must hold a JSON object")
    return data


@app.post("/ingest")
async def ingest(
    request: Request,
    x_timestamp: str = Header(..., alias="X-Timestamp"),
    x_nonce: str = Header(..., alias="X-Nonce"),
    x_signature: str = Header(..., alias="X-Signature"),
):
    data = await _signed_json(request, x_timestamp, x_nonce, x_signature)

    try:
        ingest_doc = IngestDoc.model_validate(data)
    except Exception as e:
        raise HTTPException(422, f"Invalid ingest payload: {e}")

    # Real pipeline:
    # - chunk
    # - embed via Ollama
    # - upsert into Qdrant
    if ingest_doc.collection and ingest_doc.collection not in allowed_collections():
        raise HTTPException(400, f"Collection {ingest_doc.collection!r} is not allowed (INGEST_ALLOWED_COLLECTIONS)")

    try:
        result = await ingest_docs(ingest_doc.docs, source=ingest_doc.source, tags=ingest_doc.tags or [],
                                   collection=ingest_doc.collection)
    except IngestRequestError as e:
        raise HTTPException(400, str(e))
    except EmbedderMismatchError as e:
        raise HTTPException(409, str(e))
    except RetryableOomError as e:
        raise HTTPException(503, str(e))  # info-leak: RetryableOomError only carries the fixed _OOM_MESSAGE
    except OllamaLeaseUnavailable as e:  # the GPU broker said no or not yet: busy, not an OOM
        headers = {"Retry-After": str(e.retry_after)} if e.retry_after else None
        raise HTTPException(503, e.detail, headers=headers)
    except HTTPException:
        raise
    except Exception:
        # The exception text can name Qdrant/Ollama hosts and internals: log it, don't send it.
        log.exception("ingest failed")
        raise HTTPException(502, "Ingestion pipeline failed (details in the rag-ingest log)")

    result.update({"received_docs": len(ingest_doc.docs), "source": ingest_doc.source, "tags": ingest_doc.tags or []})
    return result


class DeleteDocs(BaseModel):
    doc_ids: list[str] = Field(default_factory=list, max_length=1000, description="Doc ids to remove (the `id` they were ingested with)")
    paths: list[str] = Field(
        default_factory=list, max_length=1000,
        description="kind='code' only: paths of code docs ingested without an id (matched together with `repo`)",
    )
    repo: Optional[str] = Field(None, description="Repo of the `paths` (omit for docs ingested without a repo)")
    source: str = Field(..., min_length=1, description="Only points ingested with this source are removed")
    collection: Optional[str] = Field(None, description="Text collection (default QDRANT_COLLECTION; must be allowed)")
    kind: Literal["text", "code"] = Field("text", description="'code' targets QDRANT_COLLECTION_CODE")


@app.post("/delete")
async def delete(
    request: Request,
    x_timestamp: str = Header(..., alias="X-Timestamp"),
    x_nonce: str = Header(..., alias="X-Nonce"),
    x_signature: str = Header(..., alias="X-Signature"),
):
    """Retire docs that no longer exist (a removed wiki section, a resolved pack). Signed like /ingest."""
    data = await _signed_json(request, x_timestamp, x_nonce, x_signature)
    try:
        req = DeleteDocs.model_validate(data)
    except Exception as e:
        raise HTTPException(422, f"Invalid delete payload: {e}")
    if req.kind == "code":
        if req.collection and req.collection != QDRANT_COLLECTION_CODE:
            raise HTTPException(400, "kind='code' always targets QDRANT_COLLECTION_CODE; drop `collection`")
        collection = QDRANT_COLLECTION_CODE
    else:
        if req.paths:
            raise HTTPException(400, "`paths` only applies to kind='code'")
        collection = req.collection or QDRANT_COLLECTION
        if collection not in allowed_collections():
            raise HTTPException(400, f"Collection {collection!r} is not allowed (INGEST_ALLOWED_COLLECTIONS)")
    doc_ids = [d.strip() for d in req.doc_ids if d and d.strip()]
    paths = [p.strip() for p in req.paths if p and p.strip()]
    if not doc_ids and not paths:
        raise HTTPException(422, "nothing to delete: doc_ids (and paths) are empty")
    try:
        if paths:
            return await delete_docs(doc_ids, source=req.source, collection=collection, paths=paths, repo=req.repo)
        return await delete_docs(doc_ids, source=req.source, collection=collection)
    except Exception:
        log.exception("delete failed")
        raise HTTPException(502, "Delete failed (details in the rag-ingest log)")
