"""Run the real rag-chat on a seeded SQLite database, with fake backends, for Bombadil to explore.

    python tests/bombadil/serve.py [--ready-file PATH]

Nothing leaves the machine: every backend URL points at backends.py on a second loopback port, RAG is off, and the
database and media live in a new temporary directory. Both ports are picked by the OS and bound before the URL is
announced. Seeded titles, names, messages and prompts carry the same hostile markup as the backends' answers.

Differences from a real deployment: HTML pages get probe.js, and GET /fixture/login signs the browser in with a new
key, so a run that signs out or revokes its own key can go on.
"""

import argparse
import asyncio
import json
import logging
import os
import shutil
import signal
import socket
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import uvicorn  # noqa: E402
from backends import HOSTILE, create_backends  # noqa: E402

USER = "fixture@example.com"
PROBE = (HERE / "probe.js").read_text(encoding="utf-8")


def listen() -> tuple[socket.socket, str]:
    """A bound, listening loopback socket and its URL: a client that connects now waits instead of being refused."""
    sock = socket.create_server(("127.0.0.1", 0), backlog=128)
    return sock, f"http://127.0.0.1:{sock.getsockname()[1]}"


def configure(root: Path, backends: str) -> None:
    """The app reads its settings at import, so this runs first. Only what is named here reaches it."""
    keep = {name: os.environ[name] for name in ("PATH", "HOME", "LANG", "TMPDIR") if name in os.environ}
    os.environ.clear()
    os.environ.update(keep, **{
        "ARGUS_ENV_FILE": "off",
        "DATABASE_URL": f"sqlite+aiosqlite:///{root}/chat.db",
        "MEDIA_DIR": str(root / "media"),
        "RAG_ENABLED": "0",
        "CHAT_MODEL": "qwen3:8b",
        "OOM_WAIT_MAX_SECONDS": "0",
        "ARGUS_ADMIN_TOKEN": "fixture-admin-token",
        "RAG_CHAT_ADMIN_USERS": USER,
        "TTS_DEFAULT_ENGINE": "xtts",
        **dict.fromkeys(("OLLAMA_URL", "QDRANT_URL", "MODERNBERT_URL", "INFINITY_URL", "GUARD_URL", "WHISPER_URL",
                         "XTTS_TTS_URL", "MISO_TTS_URL", "AUDIT_API_URL"), backends),
    })


async def seed() -> list[str]:
    """Fill the database; returns the secrets of the seeded keys, which no page may ever show."""
    from app.auth import issue_api_key
    from app.db import Base, SessionLocal, engine
    from app.models.orm import Conversation, Generation, MediaAsset, Message

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with SessionLocal() as db:
        secrets = [(await issue_api_key(db, USER, name))[1] for name in ("laptop", HOSTILE)]
        for n in range(6):
            conv = Conversation(user_id=USER, title=f"{n} {HOSTILE}", summary=HOSTILE, model="qwen3:8b")
            db.add(conv)
            await db.flush()
            db.add_all(Message(conversation_id=conv.id, role=role, content=HOSTILE, seq=seq)
                       for seq, role in enumerate(("user", "assistant"), 1))
        gen = Generation(user_id=USER, provider_name=HOSTILE, capability="image", status="completed",
                         request_params_json=json.dumps({"prompt": HOSTILE}))
        db.add(gen)
        await db.flush()
        db.add(MediaAsset(generation_id=gen.id, user_id=USER, media_type="image", mime_type="image/png",
                          filename=f"{HOSTILE}.png", file_path=f"{USER}/none/none.png"))
        await db.commit()
    await engine.dispose()  # its connections belong to this event loop, not uvicorn's
    return secrets


def fixture_app(secrets: list[str]):
    from fastapi import Request
    from fastapi.responses import RedirectResponse, Response

    from app.auth import issue_api_key, set_session_cookie
    from app.db import SessionLocal
    from app.main import app

    @app.get("/fixture/login")
    async def login(request: Request):
        async with SessionLocal() as db:
            secret = (await issue_api_key(db, USER, "browser"))[1]
        secrets.append(secret)
        response = RedirectResponse("/ui/chat", status_code=303)
        set_session_cookie(response, request, secret)
        return response

    @app.middleware("http")
    async def add_probe(request: Request, call_next):
        response = await call_next(request)
        if not response.headers.get("content-type", "").startswith("text/html"):
            return response
        page = b"".join([part async for part in response.body_iterator]).decode()
        script = f"<script>{PROBE.replace('__SECRETS__', json.dumps(secrets))}</script>"
        if "<head>" not in page:
            raise RuntimeError(f"{request.url.path} has no <head> to put the probe in")
        headers = {k: v for k, v in response.headers.items() if k.lower() != "content-length"}
        return Response(page.replace("<head>", "<head>" + script, 1), response.status_code, headers)

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ready-file", help="write the URL here once listening")
    args = parser.parse_args()

    # run.sh stops this with SIGTERM, and uvicorn raises that again once it has shut down: exit through the finally.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    root = Path(tempfile.mkdtemp(prefix="rag-chat-bombadil-"))
    try:
        backend_sock, backend_url = listen()
        backends = uvicorn.Server(uvicorn.Config(create_backends(), log_level="critical"))
        threading.Thread(target=backends.run, kwargs={"sockets": [backend_sock]}, daemon=True).start()

        configure(root, backend_url)
        secrets = asyncio.run(seed())
        app = fixture_app(secrets)
        sock, url = listen()
        if args.ready_file:
            # Moved into place whole: a polling reader never sees half a URL.
            partial = Path(f"{args.ready_file}.tmp")
            partial.write_text(f"{url}/fixture/login", encoding="utf-8")
            partial.replace(args.ready_file)
        print(f"READY {url}/fixture/login", flush=True)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[sock])
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
