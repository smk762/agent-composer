"""Rewrite stored provider API keys in the current (v2, per-record salt) format.

Keys saved before v2 (a bare Fernet token under the static salt, or the older base64
formats) stay readable, and saving a key again rewrites it. This rewrites every such row
at once. Run it inside the container, with the same PROVIDER_ENCRYPTION_KEY rag-chat uses:

    docker exec rag-chat python -m app.providers.reencrypt_keys            # counts only
    docker exec rag-chat python -m app.providers.reencrypt_keys --apply    # rewrite

A row that doesn't decrypt (a wrong or missing passphrase) is left as it is and counted,
never overwritten. No key is printed.
"""

import argparse
import asyncio
import sys
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.orm import ProviderConfig
from app.providers._crypto import decrypt_value, encrypt_value, is_current


@dataclass
class Counts:
    current: int = 0
    rewritten: int = 0
    unreadable: int = 0


async def reencrypt(db: AsyncSession, *, apply: bool) -> Counts:
    """Re-encrypt every stored key not in the current format; commit only when *apply*."""
    counts = Counts()
    # FOR UPDATE: a key saved while this runs waits for the commit, so the stale plaintext read here
    # can never overwrite it (a lost update). Postgres honours it; sqlite ignores it.
    rows = (await db.execute(
        select(ProviderConfig).where(ProviderConfig.encrypted_api_key.is_not(None)).with_for_update()
    )).scalars().all()
    for row in rows:
        if not row.encrypted_api_key:
            continue
        if is_current(row.encrypted_api_key):
            counts.current += 1
            continue
        plaintext = decrypt_value(row.encrypted_api_key)
        if plaintext is None:
            counts.unreadable += 1
            continue
        row.encrypted_api_key = encrypt_value(plaintext)
        counts.rewritten += 1
    if apply:
        await db.commit()
    else:
        await db.rollback()
    return counts


async def _main(apply: bool) -> Counts:
    from app.db import SessionLocal

    async with SessionLocal() as db:
        return await reencrypt(db, apply=apply)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.providers.reencrypt_keys", description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true", help="write the re-encrypted keys (default: count only)")
    args = ap.parse_args(argv)
    c = asyncio.run(_main(args.apply))
    verb = "rewrote" if args.apply else "would rewrite"
    print(f"{verb} {c.rewritten}; already current {c.current}; unreadable (left as is) {c.unreadable}",  # noqa: T201 CLI status line
          file=sys.stderr)
    return 1 if c.unreadable else 0


if __name__ == "__main__":
    sys.exit(main())
