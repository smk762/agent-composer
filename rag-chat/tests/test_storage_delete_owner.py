"""Every public media read, write and delete must name the owner, and refuses another user's path.

A call without ``user_id`` is a TypeError (never an unscoped read or write), and a path whose first
segment isn't ``user_id`` reads nothing, writes nothing and deletes nothing.
"""

import asyncio
import tempfile
import unittest
from pathlib import Path

from app.storage import LocalMediaStore, MinioMediaStore


class _FakeS3:
    """Objects keyed by ``(Bucket, Key)``, so a call against the wrong bucket can't look right."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def head_bucket(self, **kw) -> None:
        pass

    def put_object(self, *, Bucket, Key, Body) -> None:
        self.objects[(Bucket, Key)] = Body

    def get_object(self, *, Bucket, Key):
        # A missing key fails like boto3's: ClientError NoSuchKey, never a bare KeyError.
        if (Bucket, Key) not in self.objects:
            from botocore.exceptions import ClientError

            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "The specified key does not exist."}},
                              "GetObject")
        body = self.objects[(Bucket, Key)]

        class _Body:
            def read(self_inner) -> bytes:
                return body

        return {"Body": _Body()}

    def delete_object(self, *, Bucket, Key) -> None:
        self.objects.pop((Bucket, Key), None)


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
        self.assertIn(("b", key), fake.objects)

    def test_minio_delete_hits_the_store_bucket(self) -> None:
        store, fake = _minio()
        key = asyncio.run(store.save_bytes(b"x", user_id="alice", generation_id="g", filename="a.png"))
        fake.objects[("other-bucket", key)] = b"y"
        asyncio.run(store.delete(key, user_id="alice"))
        self.assertNotIn(("b", key), fake.objects)
        self.assertIn(("other-bucket", key), fake.objects)


class ReadNeedsAnOwnerTests(unittest.TestCase):
    def test_local_read_and_resolve_without_an_owner_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            store = LocalMediaStore(d)
            rel = asyncio.run(store.save_bytes(b"x", user_id="alice", generation_id="g", filename="a.png"))
            with self.assertRaises(TypeError):
                asyncio.run(store.read_bytes(rel))
            with self.assertRaises(TypeError):
                store.resolve_path(rel)
            self.assertEqual(asyncio.run(store.read_bytes(rel, user_id="alice")), b"x")
            self.assertIsNone(store.resolve_path(rel, user_id="bob"))

    def test_minio_read_without_an_owner_is_refused(self) -> None:
        store, _ = _minio()
        key = asyncio.run(store.save_bytes(b"x", user_id="alice", generation_id="g", filename="a.png"))
        with self.assertRaises(TypeError):
            asyncio.run(store.read_bytes(key))
        self.assertEqual(asyncio.run(store.read_bytes(key, user_id="alice")), b"x")

    def test_minio_read_of_a_missing_object_is_none(self) -> None:
        # pack-agent-composer-2d1b3f0243: the fake now fails like boto3, so this takes _get's NoSuchKey path.
        store, _ = _minio()
        key = store.new_path(user_id="alice", generation_id="g", filename="a.png")
        self.assertIsNone(asyncio.run(store.read_bytes(key, user_id="alice")))


class WriteNeedsAnOwnerTests(unittest.TestCase):
    def test_local_write_cannot_overwrite_another_users_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            store = LocalMediaStore(d)
            rel = asyncio.run(store.save_bytes(b"alice's", user_id="alice", generation_id="g", filename="a.png"))
            with self.assertRaises(TypeError):
                asyncio.run(store.write_bytes(rel, b"evil"))
            with self.assertRaises(ValueError):
                asyncio.run(store.write_bytes(rel, b"evil", user_id="bob"))
            self.assertEqual((Path(d) / rel).read_bytes(), b"alice's")

    def test_minio_write_cannot_overwrite_another_users_object(self) -> None:
        store, fake = _minio()
        key = asyncio.run(store.save_bytes(b"alice's", user_id="alice", generation_id="g", filename="a.png"))
        with self.assertRaises(TypeError):
            asyncio.run(store.write_bytes(key, b"evil"))
        with self.assertRaises(ValueError):
            asyncio.run(store.write_bytes(key, b"evil", user_id="bob"))
        self.assertEqual(fake.objects[("b", key)], b"alice's")

    def test_owner_writes_to_a_fresh_path(self) -> None:
        store, fake = _minio()
        key = store.new_path(user_id="alice", generation_id="g", filename="a.png")
        asyncio.run(store.write_bytes(key, b"x", user_id="alice"))
        self.assertEqual(fake.objects[("b", key)], b"x")


if __name__ == "__main__":
    unittest.main()
