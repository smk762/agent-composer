import httpx
from qdrant_client import QdrantClient


async def fetch(url):
    client = httpx.AsyncClient()
    r = await client.get(url)
    return r.json()


def count(url):
    q = QdrantClient(url=url)
    return q.count("docs").count
