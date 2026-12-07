import asyncio
import time
from pathlib import Path


def _read(path):
    with open(path) as fh:
        return fh.read()


async def handler(path):
    await asyncio.sleep(1)
    data = await asyncio.to_thread(_read, path)

    def nested_sync_helper():
        time.sleep(0)  # runs in the thread it's handed to, not on the loop
        return Path(path).read_text()

    await asyncio.to_thread(nested_sync_helper)
    return data


def sync_caller(path):
    time.sleep(0)
    return Path(path).read_text()
