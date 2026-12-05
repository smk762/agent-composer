"""Media ``delete`` must name the owner: a call without ``user_id`` deletes nothing."""

import asyncio
import tempfile
import unittest
from pathlib import Path

from app.storage import LocalMediaStore, MinioMediaStore


class _FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def head_bucket(self, **kw) -> None:
        pass

    def put_object(self, *, Bucket, Key, Body) -> None:
        self.objects[Key] = Body

    def delete_object(self, *, Bucket, Key) -> None:
        self.objects.pop(Key, None)


def _minio() -> tuple[MinioMediaStore, _FakeS3]:
    store = MinioMediaStore(
        endpoint_url="http://minio.invalid:9000", region="us-east-1", bucket="b",
        access_key_id="k", secret_access_key="s", use_ssl=False, key_prefix="media",
    )
    store._client = fake = _FakeS3()
    return store, fake


class DeleteNeedsAnOwnerTests(unittest.TestCase):
    def test_local_delete_without_an_owner_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            store = LocalMediaStore(d)
            rel = asyncio.run(store.save_bytes(b"x", user_id="alice", generation_id="g", filename="a.png"))
            with self.assertRaises(TypeError):
                asyncio.run(store.delete(rel))
            self.assertTrue((Path(d) / rel).is_file())

    def test_minio_delete_without_an_owner_is_refused(self) -> None:
        store, fake = _minio()
        key = asyncio.run(store.save_bytes(b"x", user_id="alice", generation_id="g", filename="a.png"))
        with self.assertRaises(TypeError):
            asyncio.run(store.delete(key))
        self.assertIn(key, fake.objects)


if __name__ == "__main__":
    unittest.main()
