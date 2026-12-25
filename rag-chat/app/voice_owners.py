"""Which rag-chat user owns which voice clone.

argus-echo sees every rag-chat user as one consumer (ECHO_CLONE_TOKEN), so the per-user check is made here. An owner
is recorded per engine and companion id, because engines keep separate clone stores: the same id on two engines can
be two people's voices. A clone with no row (made before owners were recorded, or on the engine directly) is for
admins only. Give one to a user from inside the container:

    docker exec rag-chat python -m app.voice_owners                                             # list the owners
    docker exec rag-chat python -m app.voice_owners --engine xtts --clone alice --user a@b.c    # set one
"""

import argparse
import asyncio
import re
import sys
from typing import Optional

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.orm import VoiceCloneOwner

COMPANION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_CLONE_KEY_RE = re.compile(r"voice_clones/([A-Za-z0-9_-]{1,64})/prompt\.pt")


def companion_of(voice_clone_id: object) -> Optional[str]:
    """The companion id a ``voice_clone_id`` names, or None: ``voice_clones/<id>/prompt.pt`` or a bare ``<id>``,
    the two forms echo's engines take."""
    if not isinstance(voice_clone_id, str):
        return None
    if COMPANION_ID_RE.fullmatch(voice_clone_id):
        return voice_clone_id
    m = _CLONE_KEY_RE.fullmatch(voice_clone_id)
    return m.group(1) if m else None


async def owner_of(db: AsyncSession, engine: str, companion_id: str) -> Optional[str]:
    return (await db.execute(
        select(VoiceCloneOwner.user_id)
        .where(VoiceCloneOwner.engine == engine)
        .where(VoiceCloneOwner.companion_id == companion_id)
    )).scalar_one_or_none()


async def owned_ids(db: AsyncSession, engine: str, user_id: str) -> set[str]:
    return set((await db.execute(
        select(VoiceCloneOwner.companion_id)
        .where(VoiceCloneOwner.engine == engine)
        .where(VoiceCloneOwner.user_id == user_id)
    )).scalars().all())


async def engines_owned(db: AsyncSession, companion_id: str, user_id: str) -> set[str]:
    """The engines on which ``user_id`` owns the clone ``companion_id``."""
    return set((await db.execute(
        select(VoiceCloneOwner.engine)
        .where(VoiceCloneOwner.companion_id == companion_id)
        .where(VoiceCloneOwner.user_id == user_id)
    )).scalars().all())


async def set_owner(db: AsyncSession, engine: str, companion_id: str, user_id: str) -> None:
    row = await db.merge(VoiceCloneOwner(engine=engine, companion_id=companion_id, user_id=user_id))
    await db.commit()
    db.expunge(row)  # a later call must read the row again: another request may have changed it


async def clear_owner(db: AsyncSession, engine: str, companion_id: str) -> None:
    await db.execute(
        delete(VoiceCloneOwner)
        .where(VoiceCloneOwner.engine == engine)
        .where(VoiceCloneOwner.companion_id == companion_id)
    )
    await db.commit()


async def _main(engine: Optional[str], clone: Optional[str], user: Optional[str]) -> list[str]:
    from app.db import SessionLocal

    async with SessionLocal() as db:
        if engine and clone and user:
            await set_owner(db, engine, clone, user)
            return [f"{engine}/{clone}: {user}"]
        rows = (await db.execute(
            select(VoiceCloneOwner).order_by(VoiceCloneOwner.engine, VoiceCloneOwner.companion_id)
        )).scalars().all()
        return [f"{r.engine}/{r.companion_id}: {r.user_id}" for r in rows]


def main(argv: Optional[list[str]] = None) -> int:
    from app.config import TTS_ENGINES

    ap = argparse.ArgumentParser(prog="python -m app.voice_owners", description=__doc__.splitlines()[0])
    ap.add_argument("--engine", help="TTS engine that stores the clone, e.g. xtts")
    ap.add_argument("--clone", help="the clone's companion id")
    ap.add_argument("--user", help="user id that will own it (as in RAG_CHAT_ADMIN_USERS: an API key's user or an Access email)")
    args = ap.parse_args(argv)
    given = [args.engine, args.clone, args.user]
    if any(given):
        if not all(given):
            ap.error("--engine, --clone and --user go together")
        if args.engine not in TTS_ENGINES:
            ap.error(f"unknown engine {args.engine!r}; configured: {', '.join(TTS_ENGINES) or 'none'}")
        if not COMPANION_ID_RE.fullmatch(args.clone):
            ap.error("--clone must be 1-64 characters of A-Z, a-z, 0-9, _ or -")
    for line in asyncio.run(_main(*given)):
        print(line)  # noqa: T201 CLI output
    return 0


if __name__ == "__main__":
    sys.exit(main())
