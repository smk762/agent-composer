"""Bounded reads of multipart uploads, shared by the routers that buffer them."""

from argus_cortex import limits
from fastapi import HTTPException, UploadFile


async def read_upload(upload: UploadFile, field: str, limit: int) -> bytes:
    """The upload's bytes; one larger than ``limit`` is a 413, without reading the rest."""
    try:
        return await limits.read_upload(upload, limit, what=field)
    except limits.TooLarge as exc:
        raise HTTPException(413, str(exc)) from exc
