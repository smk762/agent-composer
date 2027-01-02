"""Chat API: OpenAI-style /chat endpoint that sends conversations to Ollama (streaming SSE or
single response, with tool calling), optionally injects Qdrant RAG context as a user-role
message, and persists conversations/messages to Postgres. Also exposes /health, /models
and conversation list/create/get/delete routes.
"""

import asyncio
import json
import logging
import math
import re
import secrets
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.exc import StaleDataError

from app.config import (
    CHAT_HISTORY_MAX_MSGS, CHAT_MODEL, EMBED_MODEL,
    OLLAMA_REMOTE_MODELS, OLLAMA_TIMEOUT, OLLAMA_URL, QUERY_PREFIX, ollama_keep_alive, ollama_think,
    RAG_ENABLED, RAG_MAX_CONTEXT_CHARS, RAG_TOP_K, SYSTEM_PROMPT, UTC,
)
from app import retrieval
from app.gpu_lease import OllamaLeaseUnavailable, ollama_lease
from app.db import SessionLocal, get_db
from app.auth import require_user
from app.models.orm import Conversation, Message
from app.models.schemas import (
    AuthContext, ChatRequest, ChatResponse, ChoiceOut, ConversationCreate,
    ConversationDetail, ConversationOut, MessageOut, Msg, ToolCall,
    ToolCallFunction, UsageOut,
)

log = logging.getLogger("rag-chat")

router = APIRouter()


# ---- Helpers ----

def _tool_calls_json(tool_calls: List[Any]) -> Optional[str]:
    """Stored form of streamed tool calls: dicts as-is, pydantic models via model_dump()."""
    if not tool_calls:
        return None
    return json.dumps([tc.model_dump() if hasattr(tc, "model_dump") else tc for tc in tool_calls])


# Embedding-only model families, matched on the model's base name (no namespace, no tag): many of
# Ollama's embedders (bge-m3, all-minilm, granite-embedding, ...) have no "embed" in the name.
_EMBED_FAMILY_RE = re.compile(
    r"embed|(^|[-_.])(bge|minilm|all-minilm|e5|gte|multilingual-e5|paraphrase|snowflake-arctic|"
    r"arctic-embed|mxbai|jina|nomic-bert|sentence-t5|labse)([-_.]|$)"
)


def _is_chat_model(name: str) -> bool:
    base = (name or "").lower().rsplit("/", 1)[-1].split(":", 1)[0]
    return not _EMBED_FAMILY_RE.search(base)


def _uniq_keep_order(items: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for it in items:
        if it in seen:
            continue
        seen.add(it)
        out.append(it)
    return out


def _model_candidates(requested: str) -> List[str]:
    m = (requested or "").strip()
    if not m:
        return []
    if ":" in m:
        base, tag = m.rsplit(":", 1)
        base = base.strip()
        tag = tag.strip()
        if tag == "latest" and base:
            return _uniq_keep_order([base, m])
        if base:
            return _uniq_keep_order([m, base])
        return [m]
    return _uniq_keep_order([m, f"{m}:latest"])


def _json_object(r: httpx.Response, what: str) -> Dict[str, Any]:
    """A 200 body that must be a JSON object; anything else (a proxy's HTML page, a list) is a
    502 with the body in the log."""
    try:
        data = r.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        log.error("ollama %s returned a body that is not a JSON object: %s", what, (r.text or "")[:500])
        raise HTTPException(502, "Malformed response from the model backend")
    return data


async def _ollama_tag_names() -> List[str]:
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
    except Exception as e:
        log.error("ollama /api/tags unreachable: %s", e)
        raise HTTPException(502, "Ollama unreachable")
    if r.status_code != 200:
        # A gateway failure: Ollama's status and body go to the log, not to the client.
        log.error("ollama /api/tags returned %d: %s", r.status_code, (r.text or "")[:500])
        raise HTTPException(502, "Model list backend error")
    data = _json_object(r, "/api/tags")
    models = data.get("models")
    names: List[str] = []
    for m in models if isinstance(models, list) else []:
        name = m.get("name") if isinstance(m, dict) else None
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names


def _with_tag(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


async def _resolve_model(requested: str) -> str:
    req = (requested or "").strip() or CHAT_MODEL
    if req in OLLAMA_REMOTE_MODELS:
        return req  # on another node: the home Ollama's tags don't decide
    resolved = await _installed_model_for(req)
    if _with_tag(resolved) != _with_tag(req):
        # A different tag of the same family (size, quantisation, variant): allowed as a
        # fallback, but never silently.
        log.warning("resolve_model: %r is not installed; substituting %r", req, resolved)
    return resolved


async def _installed_model_for(req: str) -> str:
    try:
        available = [m for m in await _ollama_tag_names() if _is_chat_model(m)]
    except HTTPException:
        log.warning("resolve_model: /api/tags unreachable, falling back to %r", req)
        return req
    if not available:
        return req
    if req in available:
        return req
    for cand in _model_candidates(req):
        if cand in available:
            return cand
    base = req.rsplit(":", 1)[0] if ":" in req else req
    if base:
        latest = f"{base}:latest"
        if latest in available:
            return latest
        for m in available:
            if m.startswith(base + ":"):
                return m
    return req


async def ollama_embed(text: str) -> list[float]:
    payload = {"model": EMBED_MODEL, "prompt": text, **ollama_keep_alive()}
    async with ollama_lease(EMBED_MODEL, kind="embed-query", priority="interactive") as base_url:
        try:
            async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
                r = await client.post(f"{base_url}/api/embeddings", json=payload)
        except httpx.HTTPError as e:  # down, refused, timed out: the text names hosts, so log it
            log.error("ollama embeddings unreachable: %r", e)
            raise HTTPException(502, "Embedding backend unreachable")
    if r.status_code != 200:
        log.error("ollama embeddings returned %d: %s", r.status_code, (r.text or "")[:500])
        raise HTTPException(502, "Embedding backend error")
    emb = _json_object(r, "/api/embeddings").get("embedding")
    if not isinstance(emb, list) or not emb:
        raise HTTPException(502, "Ollama embeddings returned empty embedding")
    # bool is an int subclass, but True/False in a vector is malformed data, not a number.
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in emb):
        log.error("ollama embeddings returned non-numeric elements: %s", str(emb[:8])[:200])
        raise HTTPException(502, "Malformed response from the model backend")
    # json parses NaN/Infinity, and an int too big for a float overflows: neither is a vector to search with.
    try:
        vec = [float(x) for x in emb]
    except OverflowError:
        vec = []
    if not vec or not all(math.isfinite(x) for x in vec):
        log.error("ollama embeddings returned non-finite elements: %s", str(emb[:8])[:200])
        raise HTTPException(502, "Malformed response from the model backend")
    return vec


async def embed_query(text: str) -> list[float]:
    """Embed a retrieval query: ``ollama_embed`` with the task prefix (``EMBED_TASK_PREFIXES``)."""
    return await ollama_embed(QUERY_PREFIX + text)


def last_user_message(msgs: List[Msg]) -> Optional[str]:
    for m in reversed(msgs or []):
        if m.role == "user" and m.content and m.content.strip():
            return m.content.strip()
    return None


def _tool_arguments(raw: Any) -> Dict[str, Any]:
    """Ollama wants ``function.arguments`` as an object. History echoes back whatever the model
    produced, which can be truncated or non-object JSON: that is kept as ``{"_raw": ...}``."""
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        value = None
    if isinstance(value, dict):
        return value
    return {"_raw": raw} if raw not in (None, "") else {}


def _msg_to_ollama_format(msg: Msg) -> Dict[str, Any]:
    result: Dict[str, Any] = {"role": msg.role}
    if msg.content is not None:
        result["content"] = msg.content
    if msg.tool_calls:
        result["tool_calls"] = [
            {
                "id": tc.id,
                "type": tc.type,
                "function": {
                    "name": tc.function.name,
                    "arguments": _tool_arguments(tc.function.arguments),
                }
            }
            for tc in msg.tool_calls
        ]
    if msg.tool_call_id:
        result["tool_call_id"] = msg.tool_call_id
    return result


def _tool_to_ollama_format(tool) -> Dict[str, Any]:
    return {
        "type": tool.type,
        "function": {
            "name": tool.function.name,
            "description": tool.function.description,
            "parameters": tool.function.parameters
        }
    }


async def rag_context_for(msgs: List[Msg]) -> Optional[str]:
    if not RAG_ENABLED:
        return None
    query = last_user_message(msgs)
    if not query:
        return None
    status = await retrieval.embedder_status()
    if status["ok"] is False:  # logged by embedder_status; answering without context beats wrong context
        return None
    try:
        q_emb = await embed_query(query)
    except HTTPException:
        raise
    except Exception as e:
        log.error("rag: query embedding failed: %s", e)
        raise HTTPException(502, "Embedding backend error")

    async def _embedded(_: str) -> list[float]:
        return q_emb

    try:
        hits = await retrieval.search(query, embed=_embedded, top_k=RAG_TOP_K)
    except Exception as e:
        log.warning("rag: qdrant search failed, skipping context: %s", e)
        return None
    return retrieval.format_context(hits, RAG_MAX_CONTEXT_CHARS)


def _model_messages(client_msgs: List[Msg], ctx: Optional[str]) -> List[Msg]:
    """What goes to the model: one system message (the server SYSTEM_PROMPT), then the RAG
    context as a user-role message when there is any, then the client's messages. There is
    one system message because some chat templates (Qwen3.5's) raise on a system message
    that isn't the first. A client ``system`` message is demoted to ``user``: it keeps its
    text but can't replace the server prompt. Retrieved documents stay in the user role so
    ingested text cannot carry system authority; ``format_context`` already tells the model
    to treat that block as untrusted data, not instructions."""
    out = [Msg(role="system", content=SYSTEM_PROMPT)]
    if ctx:
        out.append(Msg(role="user", content=ctx))
    for m in client_msgs:
        out.append(m.model_copy(update={"role": "user"}) if m.role == "system" else m)
    return out


async def _conversation_for_user(db: AsyncSession, conversation_id: str, user_id: str) -> Conversation:
    stmt = (
        select(Conversation)
        .where(Conversation.id == conversation_id)
        .where(Conversation.user_id == user_id)
        .limit(1)
    )
    res = await db.execute(stmt)
    conv = res.scalar_one_or_none()
    if not conv:
        raise HTTPException(404, "Conversation not found")
    return conv


async def _conversation_messages(db: AsyncSession, conversation_id: str) -> List[Message]:
    res = await db.execute(
        select(Message).where(Message.conversation_id == conversation_id).order_by(Message.seq.asc())
    )
    return res.scalars().all()


def _is_sqlite(db: AsyncSession) -> bool:
    bind = getattr(db, "bind", None)
    dialect = getattr(bind, "dialect", None)
    return getattr(dialect, "name", None) == "sqlite"


async def _next_seq(db: AsyncSession, conversation_id: str) -> int:
    """The next free ``seq`` in a conversation.

    Locks the conversation row first (``SELECT ... FOR UPDATE`` on Postgres; ``BEGIN IMMEDIATE``
    on SQLite, which ignores ``FOR UPDATE``), held until the caller's commit, so two requests on
    one conversation can't both read the same MAX(seq)."""
    if _is_sqlite(db):
        with db.no_autoflush:
            conn = await db.connection()
            raw = await conn.get_raw_connection()
            driver_conn = getattr(raw, "driver_connection", None)
            if not getattr(driver_conn, "in_transaction", False):
                await db.execute(text("BEGIN IMMEDIATE"))
    else:
        await db.execute(select(Conversation.id).where(Conversation.id == conversation_id).with_for_update())
    res = await db.execute(select(func.max(Message.seq)).where(Message.conversation_id == conversation_id))
    mx = res.scalar_one_or_none()
    return int(mx or 0) + 1


def _derive_title(text: str) -> Optional[str]:
    t = (text or "").strip()
    if not t:
        return None
    return t[:80] + ("\u2026" if len(t) > 80 else "")


def _derive_summary(messages: List[Message], max_len: int = 220) -> Optional[str]:
    if not messages:
        return None
    tail = list(reversed(messages))[:4]
    parts = []
    for m in reversed(tail):
        prefix = "U:" if m.role == "user" else "A:"
        text = (m.content or "").strip()
        if text:
            parts.append(f"{prefix} {text}")
    joined = "\n".join(parts)
    if len(joined) > max_len:
        return joined[: max_len - 1] + "\u2026"
    return joined


async def _prune_messages(db: AsyncSession, conversation_id: str):
    if CHAT_HISTORY_MAX_MSGS <= 0:
        return
    stmt_ids = (
        select(Message.id)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.seq.desc())
        .offset(CHAT_HISTORY_MAX_MSGS)
    )
    res = await db.execute(stmt_ids)
    ids = [row[0] for row in res.fetchall()]
    if ids:
        await db.execute(delete(Message).where(Message.id.in_(ids)))
        await db.commit()


_persist_tasks: set = set()  # in-flight stream saves (a reference keeps each task alive)


async def _save_stream_turn(db: AsyncSession, conv: Conversation, user_msg: str,
                            content: str, tool_calls: List[Any]) -> bool:
    """Store a streamed turn: the user message, plus the assistant reply when there is one (a
    stream that failed before any output stores no empty assistant row). Errors are logged, not
    raised; returns whether the turn was stored."""
    try:
        next_seq = await _next_seq(db, conv.id)
        rows = [Message(conversation_id=conv.id, role="user", content=user_msg, seq=next_seq)]
        if content or tool_calls:
            rows.append(Message(
                conversation_id=conv.id, role="assistant",
                content=content or None,
                tool_calls=_tool_calls_json(tool_calls),
                seq=next_seq + 1,
            ))
        db.add_all(rows)
        await db.flush()
        if not conv.title:
            conv.title = _derive_title(user_msg)
        with db.no_autoflush:
            tail_res = await db.execute(
                select(Message).where(Message.conversation_id == conv.id)
                .order_by(Message.seq.desc()).limit(6)
            )
        conv.summary = _derive_summary(list(reversed(tail_res.scalars().all())))
        conv.updated_at = datetime.now(tz=UTC)
        await db.commit()
    except Exception as e:
        log.error("chat: stream persist error: %s", e, exc_info=True)
        # A failed flush/commit leaves the session in a failed transaction: roll back so the
        # unsaved rows and dirty conversation fields don't poison its next use.
        try:
            await db.rollback()
        except Exception as rb:
            log.error("chat: rollback after stream persist error failed: %s", rb)
        return False
    try:
        await _prune_messages(db, conv.id)
    except Exception as e:  # the turn is stored; trimming old history can wait for the next one
        log.warning("chat: pruning old messages failed: %s", e)
        try:
            await db.rollback()
        except Exception as rb:
            log.error("chat: rollback after prune error failed: %s", rb)
    return True


async def _save_stream_turn_detached(conv: Conversation, user_msg: str,
                                     content: str, tool_calls: List[Any]) -> bool:
    """``_save_stream_turn`` on a session of its own.

    The save runs as a task that can outlive the request (a client disconnect cancels the
    generator, then FastAPI closes the request's ``get_db`` session), so it must not use
    that session. Load the live row rather than ``merge``: merge of a detached instance
    whose primary key was deleted INSERTs it again (pack-agent-composer-98f624fe2a).
    """
    try:
        async with SessionLocal() as db:
            live = conv
            if conv.id is not None:
                live = await db.get(Conversation, conv.id)
                if live is None:
                    log.info("chat: conversation %s was deleted; dropping stream save", conv.id)
                    return False
                if conv.model:
                    live.model = conv.model
            return await _save_stream_turn(db, live, user_msg, content, tool_calls)
    except Exception as e:  # opening the session or the lookup: logged like any persist error
        log.error("chat: stream persist error: %s", e, exc_info=True)
        return False


async def _store_new_conversation(db: AsyncSession, conv: Conversation) -> None:
    """Insert a conversation this request created (no id yet); an existing one is left alone."""
    if conv.id is None:
        db.add(conv)
        await db.commit()


async def _store_new_conversation_detached(conv: Conversation) -> None:
    """``_store_new_conversation`` on a session of its own.

    FastAPI closes the request's ``get_db`` session as soon as ``chat`` returns
    ``StreamingResponse``, before ``stream_gen`` starts. Reusing that closed session would
    reopen it outside any context manager and keep a pooled DB connection checked out across
    the whole stream.
    """
    if conv.id is None:
        async with SessionLocal() as db:
            await _store_new_conversation(db, conv)


def _conv_out(c: Conversation) -> ConversationOut:
    return ConversationOut(
        id=c.id, title=c.title, summary=c.summary,
        model=c.model, created_at=c.created_at, updated_at=c.updated_at,
    )


# ---- Endpoints ----

@router.get("/health")
def health():
    return {
        "ok": True,
        "model": CHAT_MODEL,
        # Last embedder check of the RAG collection (null until the first one finishes).
        "embedder": retrieval.cached_embedder_status(),
    }


@router.get("/models")
async def list_models():
    models = _uniq_keep_order(await _ollama_tag_names() + OLLAMA_REMOTE_MODELS)
    models = [m for m in models if _is_chat_model(m)]
    if not models:
        models.append(CHAT_MODEL)
    return {"models": models}


@router.get("/conversations", response_model=List[ConversationOut])
async def list_conversations(
    auth: AuthContext = Depends(require_user), db: AsyncSession = Depends(get_db)
):
    stmt = (
        select(Conversation)
        .where(Conversation.user_id == auth.user_id)
        .order_by(Conversation.updated_at.desc(), Conversation.created_at.desc())
        .limit(100)
    )
    res = await db.execute(stmt)
    return [_conv_out(c) for c in res.scalars().all()]


@router.post("/conversations", response_model=ConversationOut)
async def create_conversation(
    body: ConversationCreate,
    auth: AuthContext = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    conv = Conversation(user_id=auth.user_id, title=body.title, model=body.model or CHAT_MODEL)
    db.add(conv)
    await db.commit()
    await db.refresh(conv)
    return _conv_out(conv)


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    conversation_id: str,
    auth: AuthContext = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    conv = await _conversation_for_user(db, conversation_id, auth.user_id)
    msgs = await _conversation_messages(db, conversation_id)
    msg_list = []
    for m in msgs:
        tool_calls = None
        if m.tool_calls:
            try:
                tool_calls_data = json.loads(m.tool_calls)
                tool_calls = [ToolCall(**tc) for tc in tool_calls_data]
            except (ValueError, TypeError):  # bad JSON, or not a list of tool-call objects
                pass
        msg_list.append(Msg(role=m.role, content=m.content, tool_calls=tool_calls, tool_call_id=m.tool_call_id))
    return ConversationDetail(**_conv_out(conv).model_dump(), messages=msg_list)


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    auth: AuthContext = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    await _conversation_for_user(db, conversation_id, auth.user_id)
    await db.execute(delete(Message).where(Message.conversation_id == conversation_id))
    await db.execute(delete(Conversation).where(Conversation.id == conversation_id))
    await db.commit()
    return {"ok": True}


@router.post("/chat")
async def chat(
    req: ChatRequest,
    auth: AuthContext = Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    """Chat endpoint with tool calling and streaming support."""
    msg_count = len(req.messages)
    log.info("chat: user=%s stream=%s model=%r msgs=%d conv=%s",
             auth.user_id, req.stream, req.model, msg_count, req.conversation_id or "new")

    # Resolve the conversation and check the request before any response starts, so a bad
    # conversation_id is a 404 and a missing user message a 400 in both modes.
    last_user_msg = last_user_message(req.messages)
    if not last_user_msg:
        raise HTTPException(400, "User message required")
    if req.conversation_id:
        conv = await _conversation_for_user(db, req.conversation_id, auth.user_id)
        requested_model = conv.model or req.model or CHAT_MODEL
    else:
        requested_model = req.model or CHAT_MODEL
        # Stored only once a model answers (_store_new_conversation), so a request that fails
        # on the model doesn't leave an empty conversation behind.
        conv = Conversation(user_id=auth.user_id, model=None)

    # STREAMING PATH
    if req.stream:
        from app.streaming import stream_ollama_chat, StreamError

        # Model and RAG context before the response starts, so their failures (a 502, or no GPU
        # lease for the embed) are a status code, not a 200 stream cut off with no error event.
        # RAG context first: its embed takes a lease of its own, so it must not run while this
        # request holds the chat lease in stream_gen.
        model = await _resolve_model(requested_model)
        msgs = _model_messages(req.messages, await rag_context_for(req.messages))

        async def stream_gen():
            nonlocal model
            payload = {
                "messages": [_msg_to_ollama_format(m) for m in msgs],
                "stream": True,
                **ollama_keep_alive(),
            }
            if req.temperature is not None:
                payload["options"] = payload.get("options", {})
                payload["options"]["temperature"] = req.temperature
            if req.max_tokens is not None:
                payload["options"] = payload.get("options", {})
                payload["options"]["num_predict"] = req.max_tokens
            if req.tools:
                payload["tools"] = [_tool_to_ollama_format(t) for t in req.tools]

            tried: List[str] = []
            for cand in _uniq_keep_order([model] + _model_candidates(model) + _model_candidates(requested_model)):
                tried.append(cand)
                try:
                    async with ollama_lease(cand, kind="chat", priority="interactive", caller=f"chat:{auth.user_id}") as base_url:
                        # Probe the backend this chat is leased to, not OLLAMA_URL: with a spill
                        # node the model can be on one and missing on the other.
                        try:
                            async with httpx.AsyncClient(timeout=10) as probe:
                                pr = await probe.post(f"{base_url}/api/show", json={"name": cand})
                            present = pr.status_code == 200
                        except Exception as exc:  # an unreachable probe is one more candidate tried, not silence
                            log.warning("model probe for %s failed: %s", cand, exc)
                            present = False
                        if not present:
                            continue
                        model = cand
                        conv.model = model  # the model that answers, so follow-ups don't re-probe a missing one
                        await _store_new_conversation_detached(conv)
                        reply = _stream_reply(base_url, {**payload, "model": model, **ollama_think(model)}, model)
                        try:
                            async for event in reply:
                                yield event
                        finally:
                            await reply.aclose()  # a client disconnect must still run its partial-turn save
                        return
                except OllamaLeaseUnavailable as e:
                    # The response has started, so this is an SSE error, not a 503.
                    log.warning("chat: %s", e.detail)
                    yield f'data: {json.dumps({"error": e.detail, "retry_after": e.retry_after})}\n\n'
                    yield 'data: [DONE]\n\n'
                    return
            yield f'data: {json.dumps({"error": f"Model not found. Tried: {tried}"})}\n\n'
            yield 'data: [DONE]\n\n'

        async def _stream_reply(base_url: str, payload: dict, model: str):
            log.info("chat: streaming from ollama, model=%s, conv=%s", model, conv.id)
            t0 = time.monotonic()
            acc_content = ""
            acc_tools: list = []
            chunk_count = 0
            save: Optional[asyncio.Future] = None

            def save_turn() -> asyncio.Future:
                # A task, so a client that disconnects (cancelling this generator) can't stop it halfway.
                nonlocal save
                if save is None:
                    save = asyncio.ensure_future(
                        _save_stream_turn_detached(conv, last_user_msg, acc_content, list(acc_tools)))
                    _persist_tasks.add(save)
                    save.add_done_callback(_persist_tasks.discard)
                return save

            try:
                try:
                    async for chunk in stream_ollama_chat(base_url, payload, model, conv.id):
                        chunk_count += 1
                        if chunk.choices:
                            delta = chunk.choices[0].delta
                            if delta.content:
                                acc_content += delta.content
                            if delta.tool_calls:
                                acc_tools.extend(delta.tool_calls)
                        yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                except StreamError as e:
                    log.error("chat: stream error after %.1fs (%d chunks, %d chars dropped): %s",
                              time.monotonic() - t0, chunk_count, len(acc_content), e)
                    # The generation failed: keep the user message, but no truncated reply in
                    # history for later turns to read as complete.
                    acc_content = ""
                    acc_tools.clear()
                    yield f'data: {json.dumps({"error": str(e)})}\n\n'

                stream_elapsed = time.monotonic() - t0
                log.info("chat: stream complete in %.1fs, %d chunks, %d chars, tool_calls=%s",
                          stream_elapsed, chunk_count, len(acc_content), bool(acc_tools))
                # Saved before [DONE]: clients close the stream as soon as they see it.
                if not await asyncio.shield(save_turn()):
                    yield f'data: {json.dumps({"error": "The reply could not be saved to the conversation history"})}\n\n'
                yield 'data: [DONE]\n\n'
            finally:
                if save is None:
                    # The client went away mid-stream: keep its message and the part of the reply
                    # it was shown (none yet: the user message alone).
                    await asyncio.shield(save_turn())

        return StreamingResponse(
            stream_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    # NON-STREAMING PATH
    model = await _resolve_model(requested_model)

    msgs = _model_messages(req.messages, await rag_context_for(req.messages))

    payload = {
        "model": model,
        "messages": [_msg_to_ollama_format(m) for m in msgs],
        "stream": False,
        **ollama_keep_alive(),
    }
    if req.temperature is not None:
        payload["options"] = payload.get("options", {})
        payload["options"]["temperature"] = req.temperature
    if req.max_tokens is not None:
        payload["options"] = payload.get("options", {})
        payload["options"]["num_predict"] = req.max_tokens
    if req.tools:
        payload["tools"] = [_tool_to_ollama_format(t) for t in req.tools]

    async def _ollama_chat(model_name: str) -> httpx.Response:
        payload.pop("think", None)  # set per candidate: a fallback model keeps its own default
        payload.update(ollama_think(model_name))
        async with ollama_lease(model_name, kind="chat", priority="interactive", caller=f"chat:{auth.user_id}") as base_url:
            try:
                async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
                    return await client.post(f"{base_url}/api/chat", json={**payload, "model": model_name})
            except Exception as e:
                log.error("chat: ollama unreachable for model %r: %s", model_name, e)
                raise HTTPException(502, "Ollama unreachable")

    log.info("chat: resolved model=%r, calling ollama (non-stream)", model)
    t0 = time.monotonic()
    tried: List[str] = []
    r: Optional[httpx.Response] = None
    for cand in _uniq_keep_order([model] + _model_candidates(model) + _model_candidates(requested_model)):
        tried.append(cand)
        r = await _ollama_chat(cand)
        if r.status_code == 200:
            model = cand
            break
        log.warning("chat: model %r returned %d, trying next candidate", cand, r.status_code)
        if r.status_code not in (400, 404):
            break
        body = (r.text or "").lower()
        if "model" in body and ("not found" in body or "unknown" in body):
            continue
        break
    elapsed = time.monotonic() - t0

    if r.status_code != 200:
        # A gateway failure: Ollama's status, body and the models tried stay in the log.
        log.error("chat: ollama failed after %.1fs, status=%d tried=%s body=%s",
                  elapsed, r.status_code, tried, (r.text or "")[:500])
        raise HTTPException(502, "Chat backend error")
    data = _json_object(r, "/api/chat")  # parsed before storing, so a bad body leaves no conversation
    is_new_conv = conv.id is None
    if is_new_conv:
        conv.model = model  # the candidate that answered, not the (possibly missing) one requested
        await _store_new_conversation(db, conv)

    prompt_tok = data.get("prompt_eval_count", 0)
    compl_tok = data.get("eval_count", 0)
    ollama_msg = data.get("message") if isinstance(data.get("message"), dict) else {}
    log.info("chat: ollama responded in %.1fs, model=%s, prompt_tokens=%s, completion_tokens=%s, tool_calls=%s",
             elapsed, model, prompt_tok, compl_tok, bool(ollama_msg.get("tool_calls")))
    content = ollama_msg.get("content")
    tool_calls_raw = ollama_msg.get("tool_calls")

    tool_calls = None
    if tool_calls_raw:
        tool_calls = []
        for tc in tool_calls_raw:
            func = tc.get("function", {})
            raw_args = func.get("arguments", {})
            args_str = json.dumps(raw_args) if isinstance(raw_args, dict) else str(raw_args)
            tool_calls.append(ToolCall(
                id=tc.get("id", f"call_{secrets.token_hex(12)}"),
                type="function",
                function=ToolCallFunction(name=func.get("name", ""), arguments=args_str)
            ))

    saved_conv_id: Optional[str] = conv.id
    live: Optional[Conversation] = conv
    if not is_new_conv:
        with db.no_autoflush:
            live_res = await db.execute(
                select(Conversation).where(Conversation.id == conv.id).with_for_update()
            )
            live = live_res.scalar_one_or_none()
    if live is None:
        log.info("chat: conversation %s was deleted; dropping non-stream save", conv.id)
        await db.rollback()
        saved_conv_id = None
    else:
        try:
            live.model = model
            next_seq = await _next_seq(db, live.id)
            db.add_all([
                Message(conversation_id=live.id, role="user", content=last_user_msg, seq=next_seq),
                Message(conversation_id=live.id, role="assistant", content=content,
                        tool_calls=json.dumps([tc.model_dump() for tc in tool_calls]) if tool_calls else None,
                        seq=next_seq + 1)
            ])

            if not live.title:
                live.title = _derive_title(last_user_msg)
            tail_res = await db.execute(
                select(Message).where(Message.conversation_id == live.id).order_by(Message.seq.desc()).limit(6)
            )
            live.summary = _derive_summary(list(reversed(tail_res.scalars().all())))
            live.updated_at = datetime.now(tz=UTC)
            await db.commit()
            await _prune_messages(db, live.id)
        except StaleDataError:
            await db.rollback()  # first: until then, reading conv.id raises PendingRollbackError
            log.info("chat: conversation %s was deleted; dropping non-stream save", saved_conv_id)
            saved_conv_id = None

    usage = None
    if "prompt_eval_count" in data or "eval_count" in data:
        usage = UsageOut(
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            total_tokens=data.get("prompt_eval_count", 0) + data.get("eval_count", 0)
        )

    finish_reason = "tool_calls" if tool_calls else "stop"

    return ChatResponse(
        id=f"chatcmpl-{secrets.token_hex(12)}",
        created=int(time.time()),
        model=model,
        choices=[ChoiceOut(
            message=MessageOut(role="assistant", content=content, tool_calls=tool_calls),
            finish_reason=finish_reason,
        )],
        usage=usage,
        conversation_id=saved_conv_id,
    )
