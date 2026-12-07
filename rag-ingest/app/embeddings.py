"""Embedding backend abstraction.

Two backends, each pinned to one path:
* ``ollama``: one request per text against ``/api/embeddings``. Always the text path,
  because rag-chat embeds its queries with Ollama and both sides must share one vector space.
* ``infinity``: batched OpenAI-shape ``/embeddings`` against the Infinity
  sidecar. Always the code path, so we can serve a code-specialized embedder
  (default ``nomic-ai/CodeRankEmbed``).

Picking the model:
    The ``profile`` argument selects between the prose embedder
    (``EMBED_MODEL``) and the code embedder (``EMBED_MODEL_CODE``).
    For the Ollama backend, ``profile`` is ignored — Ollama is only used for
    the prose model in the legacy text path.
"""
from __future__ import annotations

import contextlib
import contextvars
import logging
import os
from dataclasses import dataclass
from typing import AsyncIterator, List, Optional, Sequence

import httpx
from argus_cortex.settings import get_int

from app.gpu_lease import ollama_lease
from app.inference_retry import InferenceWorkers, run_with_oom_wait
from app.metrics import observe_gpu_oom


EMBED_BACKEND_URL = os.getenv("EMBED_BACKEND_URL", "http://infinity:7997").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
EMBED_MODEL_CODE = os.getenv("EMBED_MODEL_CODE", "nomic-ai/CodeRankEmbed")

# Task prefixes some embedders were trained with (#32). ``nomic``: stored text is embedded as
# "search_document: <text>" and queries as "search_query: <text>". The prefix only goes into the
# embedding input; the stored ``text`` payload stays clean. rag-chat reads the same setting.
PREFIX_SCHEMES = {"none": ("", ""), "nomic": ("search_document: ", "search_query: ")}
EMBED_TASK_PREFIXES = (os.getenv("EMBED_TASK_PREFIXES", "none").strip().lower() or "none")
if EMBED_TASK_PREFIXES not in PREFIX_SCHEMES:
    raise RuntimeError(f"EMBED_TASK_PREFIXES must be one of {sorted(PREFIX_SCHEMES)}, not {EMBED_TASK_PREFIXES!r}")


def text_embedder_label(scheme: str = EMBED_TASK_PREFIXES) -> str:
    """The ``embedder`` label of text points embedded under ``scheme``."""
    return f"ollama:{EMBED_MODEL}" + ("" if scheme == "none" else f"+{scheme}-prefix")


def doc_prefix(scheme: str = EMBED_TASK_PREFIXES) -> str:
    return PREFIX_SCHEMES[scheme][0]


# Which embedder wrote a point, stored on every point as ``embedder``. rag-chat embeds its
# queries with Ollama + EMBED_MODEL (+ the same prefix scheme) and builds the same label, so it
# can tell when a collection holds vectors its queries can't be compared with.
TEXT_EMBEDDER = text_embedder_label()
TEXT_DOC_PREFIX = doc_prefix()
CODE_EMBEDDER = f"infinity:{EMBED_MODEL_CODE}"
# Strict: points without an ``embedder`` label (written before labels existed) count as a
# mismatch too. Turn on once every point of the collection is labelled.
EMBEDDER_STRICT = os.getenv("EMBEDDER_STRICT", "0").strip().lower() in ("1", "true", "yes")

if os.getenv("EMBED_BACKEND", "ollama").strip().lower() not in ("", "ollama"):
    logging.getLogger("rag-ingest.embed").warning(
        "EMBED_BACKEND=%s is ignored: text is always embedded with Ollama, the backend rag-chat "
        "queries with (code always uses Infinity)", os.getenv("EMBED_BACKEND"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434").rstrip("/")
# OLLAMA_REQUEST_KEEP_ALIVE, else OLLAMA_KEEP_ALIVE (also the Ollama daemon's default
# in compose, #53). "server" (or "none"/"off") sends no keep_alive, leaving residency
# to the Ollama server (and argus-iris, when it owns the policy). Same rule as rag-chat.
_KEEP_ALIVE_RAW = (os.getenv("OLLAMA_REQUEST_KEEP_ALIVE", "").strip()
                   or os.getenv("OLLAMA_KEEP_ALIVE", "15m").strip())
OLLAMA_KEEP_ALIVE = "" if _KEEP_ALIVE_RAW.lower() in ("", "server", "none", "off") else _KEEP_ALIVE_RAW
EMBED_TIMEOUT_S = get_int("EMBED_TIMEOUT_S", 120)
EMBED_MAX_CHARS = get_int("EMBED_MAX_CHARS", 4000)
EMBED_MIN_CHARS = get_int("EMBED_MIN_CHARS", 200)
EMBED_RETRIES = get_int("EMBED_RETRIES", 6)
OOM_WAIT_MAX_SECONDS = get_int("OOM_WAIT_MAX_SECONDS", 180)
OOM_WAIT_INTERVAL_SECONDS = get_int("OOM_WAIT_INTERVAL_SECONDS", 5)
INGEST_WORKER_CONCURRENCY = get_int("INGEST_WORKER_CONCURRENCY", 1)

_EMBED_WORKERS = InferenceWorkers(INGEST_WORKER_CONCURRENCY)


@dataclass
class EmbedResult:
    vectors: List[List[float]]
    model: str
    dim: int
    truncated: List[bool]


def _is_context_len_error(status: int, body_text: str) -> bool:
    if status not in (400, 404, 500):
        return False
    b = (body_text or "").lower()
    return ("input length exceeds the context length" in b) or (
        "context length" in b and "exceed" in b
    )


class ContextOverflowError(RuntimeError):
    """The text is too long for the embedding model even after shrinking to EMBED_MIN_CHARS.

    Typed, so the ingest path can skip such a chunk (and mark the doc incomplete) without
    matching words in an error message, which would also swallow unrelated failures."""


# The Ollama URL of the lease the current task holds, if any (text_embed_lease), and its model.
_lease_url: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("text_embed_lease_url", default=None)
_lease_model: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("text_embed_lease_model", default=None)


@contextlib.asynccontextmanager
async def text_embed_lease(model: str = EMBED_MODEL) -> AsyncIterator[None]:
    """Hold one ``ollama:<model>`` lease (argus-iris) for a run of text embeddings.

    Ingest wraps each document's chunk loop in this, so a document costs one lease, not
    two broker round trips per chunk. ``OllamaEmbeddingClient.embed`` takes its own lease
    only when none is held. A refused lease raises ``OllamaLeaseUnavailable`` here, before
    any ``run_with_oom_wait``, so it is never retried as an OOM.
    """
    if _lease_url.get() and _lease_model.get() == model:
        yield
        return
    async with ollama_lease(model, kind="embed-ingest", priority="batch", caller="rag-ingest") as url:
        token, model_token = _lease_url.set(url), _lease_model.set(model)
        try:
            yield
        finally:
            _lease_model.reset(model_token)
            _lease_url.reset(token)


class EmbeddingClient:
    async def embed(self, texts: Sequence[str], *, profile: str = "text") -> EmbedResult:
        raise NotImplementedError


class OllamaEmbeddingClient(EmbeddingClient):
    """Single-text /api/embeddings calls with prompt-shrinking on context overflow."""

    def __init__(self, *, model: str = EMBED_MODEL, prefix: str = ""):
        self.model = model
        self.prefix = prefix  # task prefix prepended to every input (see PREFIX_SCHEMES)

    async def _embed_one(self, client: httpx.AsyncClient, text: str) -> tuple[List[float], bool]:
        body = (text or "").strip()
        if not body:
            raise RuntimeError("Empty text cannot be embedded")
        original_len = len(body)
        # The prefix counts against the char budget, and shrinking never cuts into it.
        # A limit the prefix eats whole still bounds the body (at EMBED_MIN_CHARS), never lifts it.
        budget = 0
        if EMBED_MAX_CHARS > 0:
            budget = EMBED_MAX_CHARS - len(self.prefix)
            if budget <= 0:
                budget = max(1, EMBED_MIN_CHARS)
        if budget > 0 and len(body) > budget:
            body = body[:budget].strip()

        tries = max(1, EMBED_RETRIES)
        min_len = max(1, EMBED_MIN_CHARS)
        last_r: httpx.Response | None = None
        for _ in range(tries):
            prompt = self.prefix + body
            payload = {"model": self.model, "prompt": prompt}
            if OLLAMA_KEEP_ALIVE:
                payload["keep_alive"] = OLLAMA_KEEP_ALIVE
            r = await _EMBED_WORKERS.run(
                lambda: run_with_oom_wait(
                    lambda: client.post(f"{_lease_url.get() or OLLAMA_URL}/api/embeddings", json=payload),
                    max_wait_s=OOM_WAIT_MAX_SECONDS,
                    interval_s=OOM_WAIT_INTERVAL_SECONDS,
                    on_oom=lambda: observe_gpu_oom(operation="ingest_embed"),
                )
            )
            last_r = r
            if r.status_code == 200:
                data = r.json()
                emb = data.get("embedding")
                if not isinstance(emb, list) or not emb:
                    raise RuntimeError("Ollama embeddings returned empty embedding")
                return [float(x) for x in emb], len(body) != original_len

            err = r.text or ""
            if _is_context_len_error(r.status_code, err):
                if len(body) > min_len:
                    body = body[: max(min_len, len(body) // 2)].strip()
                    continue
                raise ContextOverflowError(f"Ollama embeddings: still over the context at {len(body)} chars: {err}")
            raise RuntimeError(f"Ollama embeddings failed: {r.status_code} {err}")

        if last_r is not None and _is_context_len_error(last_r.status_code, last_r.text or ""):
            raise ContextOverflowError(f"Ollama embeddings: still over the context after {tries} tries")
        if last_r is not None:
            raise RuntimeError(
                f"Ollama embeddings failed after retries: {last_r.status_code} {last_r.text}"
            )
        raise RuntimeError("Ollama embeddings failed after retries")

    async def embed(self, texts: Sequence[str], *, profile: str = "text") -> EmbedResult:
        # The Ollama backend only serves the prose model (profile is informational).
        vectors: List[List[float]] = []
        truncated: List[bool] = []
        async with text_embed_lease(self.model), httpx.AsyncClient(timeout=EMBED_TIMEOUT_S) as client:
            for t in texts:
                vec, was_trunc = await self._embed_one(client, t)
                vectors.append(vec)
                truncated.append(was_trunc)
        return EmbedResult(
            vectors=vectors,
            model=self.model,
            dim=len(vectors[0]) if vectors else 0,
            truncated=truncated,
        )


class InfinityEmbeddingClient(EmbeddingClient):
    """Batched OpenAI-compatible /embeddings against the Infinity sidecar.

    Infinity transparently handles padding and truncation against the model's
    own max_seq_len, so we don't pre-shrink the prompt. We still report
    ``truncated`` based on a coarse char heuristic for parity with the Ollama
    path and to keep payloads honest.
    """

    def __init__(
        self,
        *,
        code_model: str = EMBED_MODEL_CODE,
        text_model: str = EMBED_MODEL,
        base_url: str = EMBED_BACKEND_URL,
    ):
        self.code_model = code_model
        self.text_model = text_model
        self.base_url = base_url.rstrip("/")

    def _model_for(self, profile: str) -> str:
        return self.code_model if profile == "code" else self.text_model

    async def embed(self, texts: Sequence[str], *, profile: str = "text") -> EmbedResult:
        if not texts:
            return EmbedResult(vectors=[], model=self._model_for(profile), dim=0, truncated=[])

        model = self._model_for(profile)
        # Coarse char-level cap; Infinity will further token-truncate per-model.
        cap = EMBED_MAX_CHARS if EMBED_MAX_CHARS > 0 else None
        prepared: List[str] = []
        truncated: List[bool] = []
        for t in texts:
            s = (t or "").strip()
            if not s:
                raise RuntimeError("Empty text cannot be embedded")
            if cap is not None and len(s) > cap:
                prepared.append(s[:cap])
                truncated.append(True)
            else:
                prepared.append(s)
                truncated.append(False)

        async with httpx.AsyncClient(timeout=EMBED_TIMEOUT_S) as client:
            r = await _EMBED_WORKERS.run(
                lambda: run_with_oom_wait(
                    lambda: client.post(
                        f"{self.base_url}/embeddings",
                        json={"model": model, "input": prepared},
                    ),
                    max_wait_s=OOM_WAIT_MAX_SECONDS,
                    interval_s=OOM_WAIT_INTERVAL_SECONDS,
                    on_oom=lambda: observe_gpu_oom(operation="ingest_embed"),
                )
            )
        if r.status_code != 200:
            raise RuntimeError(f"Infinity embeddings failed: {r.status_code} {r.text}")

        body = r.json()
        data = body.get("data", [])
        if not isinstance(data, list) or len(data) != len(prepared):
            got = len(data) if isinstance(data, list) else type(data).__name__
            raise RuntimeError(f"Infinity embeddings returned unexpected shape: {got} != {len(prepared)}")
        # Place each item by its "index": a missing, duplicate or out-of-range
        # index would pair a chunk with another chunk's vector, so it's an error.
        by_index: List[Optional[dict]] = [None] * len(prepared)
        for d in data:
            try:
                idx = int(d["index"])
            except (TypeError, KeyError, ValueError):
                raise RuntimeError("Infinity embeddings returned an item without a valid index") from None
            if not 0 <= idx < len(prepared) or by_index[idx] is not None:
                raise RuntimeError(f"Infinity embeddings returned a duplicate or out-of-range index: {idx}")
            by_index[idx] = d

        vectors: List[List[float]] = []
        for d in by_index:
            emb = d.get("embedding")
            if not isinstance(emb, list) or not emb:
                raise RuntimeError("Infinity embeddings returned empty embedding")
            vectors.append([float(x) for x in emb])

        return EmbedResult(
            vectors=vectors,
            model=model,
            dim=len(vectors[0]) if vectors else 0,
            truncated=truncated,
        )


# ---- Reranker (Infinity only) ------------------------------------------------

RERANK_ENABLED = os.getenv("RERANK_ENABLED", "0") == "1"
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")


async def rerank(query: str, docs: Sequence[str], *, top_k: int) -> List[int]:
    """Return indices into ``docs`` sorted by descending relevance.

    Falls back to the natural input order (truncated to ``top_k``) when
    reranking is disabled or no docs are supplied.
    """
    if not RERANK_ENABLED or not docs:
        return list(range(min(top_k, len(docs))))

    async with httpx.AsyncClient(timeout=EMBED_TIMEOUT_S) as client:
        r = await client.post(
            f"{EMBED_BACKEND_URL}/rerank",
            json={
                "model": RERANK_MODEL,
                "query": query,
                "documents": list(docs),
                "top_n": top_k,
            },
        )
    if r.status_code != 200:
        raise RuntimeError(f"Infinity rerank failed: {r.status_code} {r.text}")
    results = r.json().get("results", [])
    if not isinstance(results, list):
        raise RuntimeError(f"Infinity rerank returned unexpected shape: {type(results).__name__}")
    # Don't trust the backend to sort, honour top_n or stay in range.
    scored = []
    for item in results:
        try:
            idx, score = int(item["index"]), float(item["relevance_score"])
        except (TypeError, KeyError, ValueError):
            raise RuntimeError("Infinity rerank returned a malformed result") from None
        if 0 <= idx < len(docs):
            scored.append((score, idx))
    scored.sort(key=lambda s: s[0], reverse=True)
    out: List[int] = []
    for _, idx in scored:
        if idx not in out:
            out.append(idx)
    return out[: max(0, top_k)]
