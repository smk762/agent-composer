"""Which rag-chat user owns which voice clone.

argus-echo sees every rag-chat user as one consumer (ECHO_CLONE_TOKEN), so the per-user check is made here. An owner
is recorded per engine and companion id, because engines keep separate clone stores: the same id on two engines can
be two people's voices. A clone with no row (made before owners were recorded, or on the engine directly) is for
admins only. Give one to a user from inside the container:

    docker exec rag-chat python -m app.voice_owners                                             # list the owners
    docker exec rag-chat python -m app.voice_owners --engine xtts --clone alice --user a@b.c    # set one

While a create may still land on the clone, it can't be given to anyone but that create's owner.
"""

import argparse
import asyncio
import re
import sys
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import delete, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.orm import VoiceCloneOwner

COMPANION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_CLONE_KEY_RE = re.compile(r"voice_clones/([A-Za-z0-9_-]{1,64})/prompt\.pt")
# How long a create rag-chat lost sight of may still be stored by the engine, which finishes it whoever is waiting and
# overwrites whatever has the id by then. The id stays its maker's that long.
PENDING_FOR = timedelta(hours=1)
# The user id of a row that keeps an id whose voice is nobody's (admins only). No signed-in user's id is empty.
NOBODY = ""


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


async def owner_and_pending(db: AsyncSession, engine: str, companion_id: str) -> tuple[Optional[str], Optional[datetime]]:
    """The clone's owner, and until when a create of theirs may still land (None when none can)."""
    row = (await db.execute(
        select(VoiceCloneOwner.user_id, VoiceCloneOwner.pending_until)
        .where(VoiceCloneOwner.engine == engine)
        .where(VoiceCloneOwner.companion_id == companion_id)
    )).one_or_none()
    if row is None:
        return None, None
    until = row.pending_until
    if until is not None and until.tzinfo is None:  # SQLite drops the zone
        until = until.replace(tzinfo=timezone.utc)
    return row.user_id, until if until and until > datetime.now(timezone.utc) else None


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


async def set_owner(
    db: AsyncSession, engine: str, companion_id: str, user_id: str, pending_until: Optional[datetime] = None
) -> None:
    row = await db.merge(VoiceCloneOwner(
        engine=engine, companion_id=companion_id, user_id=user_id, pending_until=pending_until))
    await db.commit()
    db.expunge(row)  # a later call must read the row again: another request may have changed it


async def clear_owner(db: AsyncSession, engine: str, companion_id: str) -> None:
    """Forget the owner, unless a create of theirs may still land."""
    until = VoiceCloneOwner.pending_until
    query = (
        delete(VoiceCloneOwner)
        .where(VoiceCloneOwner.engine == engine)
        .where(VoiceCloneOwner.companion_id == companion_id)
        .where(or_(until.is_(None), until <= datetime.now(timezone.utc)))
    )
    await db.execute(query, execution_options={"synchronize_session": False})
    await db.commit()


async def put_back(
    db: AsyncSession, engine: str, companion_id: str, reserved: tuple[str, datetime],
    owner: Optional[str], pending_until: Optional[datetime],
) -> None:
    """Make the row ``owner``'s and ``pending_until`` again (``owner`` None: no row), if it still says ``reserved``
    (user id, pending until). One statement, so a change another request made meanwhile is never overwritten."""
    query = delete(VoiceCloneOwner) if owner is None else (
        update(VoiceCloneOwner).values(user_id=owner, pending_until=pending_until))
    user_id, until = reserved
    query = (
        query.where(VoiceCloneOwner.engine == engine)
        .where(VoiceCloneOwner.companion_id == companion_id)
        .where(VoiceCloneOwner.user_id == user_id)
        .where(VoiceCloneOwner.pending_until == until)
    )
    await db.execute(query, execution_options={"synchronize_session": False})
    await db.commit()


async def _main(engine: Optional[str], clone: Optional[str], user: Optional[str]) -> list[str]:
    from app.db import SessionLocal

    async with SessionLocal() as db:
        if engine and clone and user:
            owner, pending = await owner_and_pending(db, engine, clone)
            if pending and owner != user:
                raise SystemExit(f"{engine}/{clone}: a create that timed out may still store someone else's voice under "
                                 f"this id until {pending:%Y-%m-%d %H:%M} UTC. Try again then, and check whose voice it is.")
            await set_owner(db, engine, clone, user, pending)
            return [f"{engine}/{clone}: {user}"]
        rows = (await db.execute(
            select(VoiceCloneOwner).order_by(VoiceCloneOwner.engine, VoiceCloneOwner.companion_id)
        )).scalars().all()
        return [f"{r.engine}/{r.companion_id}: {r.user_id or '(nobody)'}" for r in rows]


def main(argv: Optional[list[str]] = None) -> int:
    from app.config import TTS_ENGINES

    ap = argparse.ArgumentParser(prog="python -m app.voice_owners", description=__doc__.splitlines()[0])
    ap.add_argument("--engine", help="TTS engine that stores the clone, e.g. xtts")
    ap.add_argument("--clone", help="the clone's companion id")
    ap.add_argument("--user", help="user id that will own it: an API key's user or an Access email, in exactly the same case")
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
