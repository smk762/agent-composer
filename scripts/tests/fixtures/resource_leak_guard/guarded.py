import httpx
from qdrant_client import QdrantClient


async def fetch(url):
    async with httpx.AsyncClient() as client:
        r = await client.get(url)
    return r.json()


def count(url):
    q = QdrantClient(url=url)
    try:
        return q.count("docs").count
    finally:
        q.close()


def make_client(url):
    client = httpx.Client(base_url=url)
    return client  # the caller owns it


class Store:
    def __init__(self, url):
        self.client = QdrantClient(url=url)  # lives as long as the store
