"""Stand-ins for everything rag-chat calls: Ollama, ModernBERT, the guard and the voice engines.

One app on one port, no models. Text a backend controls carries HOSTILE markup, and the chat model takes
turns answering well and failing in each way a real one can (REPLIES).
"""

import asyncio
import itertools
import json

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

# Leaves a [data-pwned] element behind if a page puts it in its markup: as an element, or out of an attribute
# in either quote. Its own values are unquoted: another quote would end the attribute early or swallow the tag.
# The page probe looks for the element, and for the flag onerror sets.
HOSTILE = """<img src=x data-pwned=1 onerror=window.__pwned=1>" data-pwned=1 ' data-pwned=1"""

REPLIES = ("markup", "error line", "answer", "cut off", "http 500", "empty", "dropped")
MODELS = ("qwen3:8b", f"other:{HOSTILE}")


def _line(**fields) -> str:
    return json.dumps(fields) + "\n"


async def _tokens(kind: str, key: str):
    """Ollama's NDJSON for one reply; *key* is where /api/chat and /api/generate put the text."""
    def token(text: str) -> str:
        return _line(message={"role": "assistant", "content": text}) if key == "message" else _line(response=text)

    text = HOSTILE if kind == "markup" else "A few words of an answer."
    if kind != "empty":
        for word in text.split(" "):
            yield token(word + " ")
            await asyncio.sleep(0.06)  # long enough for a click to land while the reply streams
    if kind == "error line":
        yield _line(error="model runner crashed")
    elif kind == "dropped":
        raise ConnectionError("the fixture drops this reply")
    elif kind != "cut off":
        yield _line(done=True, done_reason="stop")


def create_backends() -> FastAPI:
    app = FastAPI()
    replies = itertools.cycle(REPLIES)
    verdicts = itertools.cycle((True, False, None))
    state = {"model": "unloaded"}

    @app.get("/api/tags")
    def tags():
        return {"models": [{"name": name} for name in MODELS]}

    @app.post("/api/show")
    def show():
        return {}

    @app.get("/api/ps")
    def ps():
        return {"models": []}

    @app.post("/api/chat")
    def chat():
        kind = next(replies)
        if kind == "http 500":
            return JSONResponse({"error": "out of memory"}, status_code=500)
        return StreamingResponse(_tokens(kind, "message"), media_type="application/x-ndjson")

    @app.post("/api/generate")
    async def generate(request: Request):
        if not (await request.json()).get("stream"):
            return {"response": f"Notes. {HOSTILE}", "done": True}
        return StreamingResponse(_tokens(next(replies), "response"), media_type="application/x-ndjson")

    @app.get("/model/status")
    def model_status():
        return {"state": state["model"], "device": "cpu", "gpu_capable": False, "configured_device": "cpu",
                "keep_alive_gpu": 60}

    @app.post("/model/{action}")
    def model_action(action: str):
        state["model"] = "gpu" if action == "load" else "cpu" if action == "evict" else "unloaded"
        return {"state": state["model"], "device": "cpu"}

    @app.get("/labels")
    def labels():
        return {"labels": ["calm", "tense", 'quoted " label']}

    @app.post("/classify")
    def classify():
        return {"labels": ["calm", HOSTILE], "scores": [0.9, 0.4], "elapsed_ms": 3, "model": "modernbert",
                "mode": "zero-shot"}

    @app.post("/api/guard/check")
    def guard():
        safe = next(verdicts)
        if safe is None:
            return JSONResponse({"detail": HOSTILE}, status_code=422)
        rule = "" if safe else HOSTILE
        return {"safe": safe, "verdict": "safe" if safe else "unsafe", "rule": rule, "explanation": HOSTILE,
                "categories": [] if safe else [{"code": rule, "label": rule, "why": HOSTILE}],
                "model": HOSTILE, "thinking": "fast"}

    @app.get("/health")
    def health():
        return {"status": "ok", "model": "fixture"}

    @app.get("/speakers")
    def speakers():
        return {"speakers": [{"id": "ana", "name": HOSTILE}, "ben"]}

    @app.get("/clones")
    def list_clones():
        return {"clones": [{"companion_id": "alice", "voice_clone_id": "voice_clones/alice", "name": HOSTILE}]}

    @app.delete("/clones/{companion_id}")
    def delete_clone(companion_id: str):
        return {"ok": True}  # but it stays listed: its name is what the pages are tested with

    @app.post("/synthesise")
    def synthesise():
        return {"audio_url": "", "duration": 0.1}

    @app.post("/synthesise/stream")
    def pcm():
        return Response(b"\0" * 9600, media_type="application/octet-stream")

    @app.post("/transcribe")
    def transcribe():
        return {"text": HOSTILE, "language": "en"}

    return app
