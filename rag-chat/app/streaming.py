"""
Streaming support for rag-chat.
Server-Sent Events (SSE) implementation for token-by-token responses.

stream_ollama_chat() yields StreamChunk objects (not raw SSE strings).
The caller is responsible for serializing to SSE format, which avoids
the overhead of double serialize/deserialize for accumulation.
"""

import json
import logging
import secrets
import time
from typing import AsyncIterator, Any, Dict, List, Optional

import httpx
from pydantic import BaseModel

from app.config import OLLAMA_TIMEOUT

log = logging.getLogger("rag-chat.stream")


class StreamDelta(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None
    tool_calls: Optional[List[Any]] = None  # ToolCall-like dicts


class StreamChoice(BaseModel):
    delta: StreamDelta
    finish_reason: Optional[str] = None
    index: int = 0


class StreamChunk(BaseModel):
    """OpenAI-compatible streaming chunk format."""
    id: str
    created: int
    model: str
    choices: List[StreamChoice]
    conversation_id: Optional[str] = None


async def stream_ollama_chat(
    url: str,
    payload: Dict[str, Any],
    model: str,
    conversation_id: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> AsyncIterator[StreamChunk]:
    """
    Stream chat responses from Ollama, yielding StreamChunk objects.

    Callers should serialize chunks to SSE themselves, e.g.:
        for chunk in stream_ollama_chat(...):
            yield f"data: {chunk.model_dump_json(exclude_none=True)}\\n\\n"
        yield "data: [DONE]\\n\\n"

    If *client* is provided it will be used as-is (caller manages its
    lifecycle).  Otherwise a temporary client is created per call.
    """
    payload = {**payload, "stream": True}  # a copy: the caller's dict is left as it was

    # All chunks in a single stream share the same id and creation timestamp,
    # consistent with the OpenAI streaming format.
    chunk_id = f"chatcmpl-{secrets.token_hex(12)}"
    created = int(time.time())

    owns_client = client is None
    if owns_client:
        client = httpx.AsyncClient(timeout=OLLAMA_TIMEOUT)

    try:
        async with client.stream("POST", f"{url}/api/chat", json=payload) as response:
            if response.status_code != 200:
                error_body = (await response.aread()).decode("utf-8", errors="replace")
                # The body (hosts, model paths, stack text) stays in the log; callers send the
                # StreamError's text to the client.
                log.error("ollama stream error %d: %s", response.status_code, error_body[:500])
                raise StreamError(f"upstream model error (status {response.status_code})")

            # First chunk: send role
            yield StreamChunk(
                id=chunk_id,
                created=created,
                model=model,
                choices=[StreamChoice(
                    delta=StreamDelta(role="assistant"),
                    index=0,
                )],
                conversation_id=conversation_id,
            )

            # Stream tokens
            accumulated_tool_calls: List[Dict[str, Any]] = []
            saw_done = False
            async for line in response.aiter_lines():
                if not line.strip():
                    continue

                try:
                    chunk_data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if not isinstance(chunk_data, dict):
                    continue

                # Ollama can answer 200 and then report a failure (OOM, unload, context overflow)
                # as an {"error": ...} line: surface it rather than ending as a normal completion.
                if chunk_data.get("error"):
                    log.error("ollama error mid-stream: %s", str(chunk_data["error"])[:500])
                    raise StreamError("upstream model error mid-stream")

                message = chunk_data.get("message")
                if not isinstance(message, dict):
                    message = {}
                content = message.get("content")
                tool_calls = message.get("tool_calls")
                done = chunk_data.get("done", False)

                # Handle content token
                if content:
                    yield StreamChunk(
                        id=chunk_id,
                        created=created,
                        model=model,
                        choices=[StreamChoice(
                            delta=StreamDelta(content=content),
                            index=0,
                        )],
                        conversation_id=conversation_id,
                    )

                # Accumulate tool calls from Ollama: newer versions send each
                # call in its own chunk, so replacing would keep only the last.
                if tool_calls:
                    accumulated_tool_calls.extend(tool_calls)

                # Final chunk
                if done:
                    if accumulated_tool_calls:
                        formatted_tool_calls = []
                        for i, tc in enumerate(accumulated_tool_calls):
                            func = tc.get("function", {})
                            # Ollama returns arguments as a dict; OpenAI
                            # format requires a JSON string.
                            raw_args = func.get("arguments", {})
                            args_str = (
                                json.dumps(raw_args)
                                if isinstance(raw_args, dict)
                                else str(raw_args)
                            )
                            formatted_tool_calls.append({
                                # OpenAI streaming deltas key each call by index.
                                "index": i,
                                "id": tc.get("id", f"call_{secrets.token_hex(12)}"),
                                "type": "function",
                                "function": {
                                    "name": func.get("name", ""),
                                    "arguments": args_str,
                                },
                            })

                        yield StreamChunk(
                            id=chunk_id,
                            created=created,
                            model=model,
                            choices=[StreamChoice(
                                delta=StreamDelta(tool_calls=formatted_tool_calls),
                                finish_reason="tool_calls",
                                index=0,
                            )],
                            conversation_id=conversation_id,
                        )
                    else:
                        # Regular completion. Ollama's done_reason "length" means the
                        # answer was cut off (num_predict or context limit): say so.
                        finish_reason = "length" if chunk_data.get("done_reason") == "length" else "stop"
                        yield StreamChunk(
                            id=chunk_id,
                            created=created,
                            model=model,
                            choices=[StreamChoice(
                                delta=StreamDelta(),
                                finish_reason=finish_reason,
                                index=0,
                            )],
                            conversation_id=conversation_id,
                        )
                    saw_done = True
                    break

            if not saw_done:
                raise StreamError("Ollama stream ended before its final (done) message")

    except StreamError:
        raise
    except Exception as e:
        log.error("ollama stream failed: %r", e)  # the text can name hosts: log only
        raise StreamError("upstream model stream failed") from e
    finally:
        if owns_client:
            await client.aclose()


class StreamError(Exception):
    """Raised when streaming from Ollama fails. Its text is client-safe (no upstream body or
    exception text): the detail is logged where it is raised."""
