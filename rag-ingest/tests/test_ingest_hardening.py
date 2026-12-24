"""Ingest edge cases: context-overflow shrinking, blank code windows, delete scoping,
per-collection prune, the embedder guard's cache and message, flag parsing, reembed's CLI."""

import asyncio
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

_NONCE_TEMP_DIR = tempfile.TemporaryDirectory(prefix="ingest-test-")
os.environ["INGEST_NONCE_DB"] = os.path.join(_NONCE_TEMP_DIR.name, "nonces.db")
import atexit
atexit.register(_NONCE_TEMP_DIR.cleanup)

from qdrant_client import AsyncQdrantClient

from app import embeddings as em
from app import ingest_pipeline as ip
from app import reembed

SERVICE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _Resp:
    def __init__(self, status=200, text=""):
        self.status_code, self.text = status, text

    def json(self):
        return {"embedding": [0.1, 0.2, 0.3]}


class _OverflowingOllama:
    """httpx.AsyncClient stand-in: a context-length error while the prompt is over ``limit``."""

    def __init__(self, limit):
        self.limit, self.prompts = limit, []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None):
        self.prompts.append(json["prompt"])
        if len(json["prompt"]) > self.limit:
            return _Resp(400, "input length exceeds the context length")
        return _Resp()


class Embedder:
    """Deterministic vectors; refuses blank input like the real clients do."""

    def __init__(self, dim=4):
        self.dim, self.seen = dim, []

    async def embed(self, texts, profile="text"):
        for t in texts:
            if not (t or "").strip():
                raise RuntimeError("Empty text cannot be embedded")
        self.seen += list(texts)
        return SimpleNamespace(vectors=[[1.0, float(len(t) % 7), 0.5, 0.25][: self.dim] for t in texts],
                               truncated=[False] * len(texts), dim=self.dim)


class ShrinkTests(unittest.TestCase):
    def test_shrinks_until_it_fits_however_many_halvings_that_takes(self):
        c = _OverflowingOllama(limit=100)
        client = em.OllamaEmbeddingClient()
        with mock.patch.object(em, "EMBED_MAX_CHARS", 0), mock.patch.object(em, "EMBED_MIN_CHARS", 10):
            vec, truncated = asyncio.run(client._embed_one(c, "z" * 100_000))
        self.assertTrue(vec and truncated)
        self.assertLessEqual(len(c.prompts[-1]), 100)
        self.assertGreater(len(c.prompts), 6)  # more halvings than the old EMBED_RETRIES default

    def test_an_overflowing_chunk_is_ingested_shortened_not_skipped(self):
        q = AsyncQdrantClient(location=":memory:")

        async def _close():
            return None
        q.close = _close
        ip._INDEXED.clear()
        ip._EMBEDDER_OK.clear()
        fake = _OverflowingOllama(limit=10)
        with mock.patch.object(ip, "AsyncQdrantClient", lambda url=None: q), \
                mock.patch.object(ip, "_text_client", em.OllamaEmbeddingClient()), \
                mock.patch.object(ip, "RETRIEVAL_PROFILE", "text"), \
                mock.patch.object(ip, "CHUNK_SIZE", 2000), \
                mock.patch.object(em, "EMBED_MAX_CHARS", 0), mock.patch.object(em, "EMBED_MIN_CHARS", 1), \
                mock.patch.object(em.httpx, "AsyncClient", lambda **kw: fake):
            res = asyncio.run(ip.ingest_docs([{"id": "big", "text": "w" * 2000}], source="s", tags=[]))
        self.assertEqual((res["skipped_chunks"], res["truncated_chunks"], res["upserted"]), (0, 1, 1))
        self.assertEqual(res["incomplete_docs"], [])


class _QdrantCase(unittest.TestCase):
    def setUp(self):
        self.q = AsyncQdrantClient(location=":memory:")

        async def _close():
            return None
        self.q.close = _close
        ip._INDEXED.clear()
        ip._EMBEDDER_OK.clear()
        self.patches = [
            mock.patch.object(ip, "AsyncQdrantClient", lambda url=None: self.q),
            mock.patch.object(ip, "_text_client", Embedder()),
            mock.patch.object(ip, "_get_code_client", lambda: Embedder()),
            mock.patch.object(ip, "HYBRID_SPARSE", False),
            mock.patch.object(ip, "RETRIEVAL_PROFILE", "text"),
        ]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in self.patches])

    def ingest(self, docs, source="s"):
        return asyncio.run(ip.ingest_docs(docs, source=source, tags=[]))

    def payloads(self, collection):
        pts, _ = asyncio.run(self.q.scroll(collection, limit=1000, with_payload=True))
        return [p.payload for p in pts]


class CodeChunkTests(_QdrantCase):
    def test_a_blank_window_does_not_fail_the_request(self):
        from app.code_chunker import CODE_CHUNK_MAX_CHARS

        src = "x = 1\n" + " " * (3 * CODE_CHUNK_MAX_CHARS) + "\ny = 2\n"
        res = self.ingest([{"kind": "code", "path": "notes.txt", "repo": "r", "text": src}])
        self.assertGreater(res["upserted"], 0)
        self.assertTrue(all(p["text"].strip() for p in self.payloads(ip.QDRANT_COLLECTION_CODE)))


class TextChunkSizeTests(_QdrantCase):
    def test_a_prefix_longer_than_the_limit_still_chunks_the_doc(self):
        with mock.patch.object(ip, "EMBED_MAX_CHARS", 10), mock.patch.object(ip, "EMBED_MIN_CHARS", 50), \
                mock.patch.object(ip, "TEXT_DOC_PREFIX", "search_document: "), \
                mock.patch.object(ip, "CHUNK_OVERLAP", 0):
            res = self.ingest([{"id": "d", "text": "q" * 500}])
        self.assertEqual(res["effective_chunk_size"], 50)
        self.assertEqual(res["chunks"], 10)  # not the whole doc as one chunk


class DeleteScopeTests(_QdrantCase):
    def _code(self, src, repo):
        return self.ingest([{"kind": "code", "path": "pkg/mod.py", "repo": repo, "text": src}])

    def test_empty_repo_resend_replaces_the_old_version(self):
        self._code("def a():\n    return 1\n\n\ndef b():\n    return 2\n", repo="")
        self._code("def a():\n    return 1\n", repo="other")
        self._code("def c():\n    return 3\n", repo="")
        got = sorted((p["repo"] or "", p["symbol"]) for p in self.payloads(ip.QDRANT_COLLECTION_CODE))
        self.assertEqual(got, [("", "c"), ("other", "a")])

    def test_delete_by_path_with_empty_repo_spares_other_repos(self):
        self._code("def a():\n    return 1\n", repo="")
        self._code("def a():\n    return 1\n", repo="other")
        asyncio.run(ip.delete_docs([], source="s", collection=ip.QDRANT_COLLECTION_CODE,
                                   paths=["pkg/mod.py"], repo=""))
        self.assertEqual([p["repo"] for p in self.payloads(ip.QDRANT_COLLECTION_CODE)], ["other"])

    def test_delete_needs_a_source(self):
        self.ingest([{"id": "a", "text": "mine"}], source="s")
        for source in (None, "", "  "):
            with self.assertRaises(ip.IngestRequestError):
                asyncio.run(ip.delete_docs(["a"], source=source, collection=ip.QDRANT_COLLECTION))
        self.assertEqual(len(self.payloads(ip.QDRANT_COLLECTION)), 1)


class CrossCollectionTests(_QdrantCase):
    def test_a_failed_code_upsert_still_retires_the_old_text_version(self):
        self.ingest([{"id": "t", "text": "old prose"}])
        real_upsert = self.q.upsert

        async def upsert(collection_name, **kw):
            if collection_name == ip.QDRANT_COLLECTION_CODE:
                raise RuntimeError("qdrant write failed")
            return await real_upsert(collection_name=collection_name, **kw)

        with mock.patch.object(self.q, "upsert", upsert), self.assertRaises(RuntimeError):
            self.ingest([{"id": "t", "text": "new prose"},
                         {"kind": "code", "path": "m.py", "text": "def f():\n    return 1\n"}])
        self.assertEqual([p["text"] for p in self.payloads(ip.QDRANT_COLLECTION)], ["new prose"])


class EmbedderGuardTests(_QdrantCase):
    def test_a_missing_collection_is_not_cached_as_safe(self):
        coll = ip.QDRANT_COLLECTION
        asyncio.run(ip._check_embedder(self.q, coll, ip.TEXT_EMBEDDER))  # absent: passes
        asyncio.run(self.q.create_collection(coll, vectors_config=ip.qm.VectorParams(size=2, distance=ip.qm.Distance.COSINE)))
        asyncio.run(self.q.upsert(coll, points=[ip.qm.PointStruct(id=1, vector=[1.0, 0.0],
                                                                    payload={"embedder": "infinity:other"})]))
        with self.assertRaises(ip.EmbedderMismatchError):
            asyncio.run(ip._check_embedder(self.q, coll, ip.TEXT_EMBEDDER))

    def test_a_passed_check_expires(self):
        coll = ip.QDRANT_COLLECTION
        self.ingest([{"id": "a", "text": "mine"}])
        asyncio.run(ip._check_embedder(self.q, coll, ip.TEXT_EMBEDDER))  # passes and is cached
        asyncio.run(self.q.set_payload(coll, {"embedder": "infinity:other"}, points=ip.qm.Filter()))
        asyncio.run(ip._check_embedder(self.q, coll, ip.TEXT_EMBEDDER))  # still cached
        with mock.patch.object(ip, "EMBEDDER_CHECK_TTL_S", 0), self.assertRaises(ip.EmbedderMismatchError):
            asyncio.run(ip._check_embedder(self.q, coll, ip.TEXT_EMBEDDER))

    def test_mismatch_names_every_other_embedder(self):
        coll = ip.QDRANT_COLLECTION
        asyncio.run(self.q.create_collection(coll, vectors_config=ip.qm.VectorParams(size=2, distance=ip.qm.Distance.COSINE)))
        pts = [ip.qm.PointStruct(id=i, vector=[1.0, 0.0], payload={"embedder": "model-a"}) for i in range(1, 31)]
        pts.append(ip.qm.PointStruct(id=99, vector=[1.0, 0.0], payload={"embedder": "model-b"}))
        asyncio.run(self.q.upsert(coll, points=pts))
        with self.assertRaises(ip.EmbedderMismatchError) as cm:
            asyncio.run(ip._check_embedder(self.q, coll, ip.TEXT_EMBEDDER))
        self.assertIn("31 point(s)", str(cm.exception))
        self.assertIn("model-a", str(cm.exception))
        self.assertIn("model-b", str(cm.exception))

    def _labelled(self, coll, payloads):
        asyncio.run(self.q.create_collection(coll, vectors_config=ip.qm.VectorParams(size=2, distance=ip.qm.Distance.COSINE)))
        asyncio.run(self.q.upsert(coll, points=[ip.qm.PointStruct(id=i, vector=[1.0, 0.0], payload=p)
                                                for i, p in enumerate(payloads, 1)]))

    def _mismatch(self, coll):
        with self.assertRaises(ip.EmbedderMismatchError) as cm:
            asyncio.run(ip._check_embedder(self.q, coll, ip.TEXT_EMBEDDER))
        return str(cm.exception)

    def test_exactly_the_listed_maximum_is_not_marked_truncated(self):
        self._labelled(ip.QDRANT_COLLECTION, [{"embedder": f"model-{i:02d}"} for i in range(ip._MAX_LABELS_LISTED)])
        msg = self._mismatch(ip.QDRANT_COLLECTION)
        self.assertIn(f"model-{ip._MAX_LABELS_LISTED - 1:02d};", msg)
        self.assertNotIn("...", msg)

    def test_more_labels_than_the_listed_maximum_are_marked_truncated(self):
        self._labelled(ip.QDRANT_COLLECTION, [{"embedder": f"model-{i:02d}"} for i in range(ip._MAX_LABELS_LISTED + 1)])
        self.assertIn(", ...;", self._mismatch(ip.QDRANT_COLLECTION))

    def test_other_labels_stay_inside_the_filter_scope(self):
        coll = ip.QDRANT_COLLECTION
        self._labelled(coll, [{"embedder": "model-a", "source": "mine"}, {"embedder": "model-b", "source": "theirs"}])
        flt = ip.other_embedders_filter(ip.TEXT_EMBEDDER)
        flt.must = [ip.qm.FieldCondition(key="source", match=ip.qm.MatchValue(value="mine"))]
        self.assertEqual(asyncio.run(ip._other_labels(self.q, coll, flt)), ["model-a"])


def _run(code, env_extra=None, flags=()):
    env = {**os.environ, "INGEST_SHARED_SECRET": "test-only-secret-0123456789abcdef", **(env_extra or {})}
    return subprocess.run([sys.executable, *flags, "-c", code], cwd=SERVICE_DIR, env=env,
                          capture_output=True, text=True, timeout=120)


class FlagTests(unittest.TestCase):
    def test_rerank_enabled_accepts_the_usual_truthy_spellings(self):
        for value, expected in (("1", True), ("true", True), ("YES", True), (" True ", True), ("0", False), ("no", False)):
            r = _run("from app import embeddings as e; print(e.RERANK_ENABLED)", {"RERANK_ENABLED": value})
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.strip(), str(expected), value)


class ReembedCliTests(unittest.TestCase):
    def test_batch_must_be_positive(self):
        for bad in ("0", "-5", "x"):
            with mock.patch.object(reembed, "sync") as sync, mock.patch("sys.stderr"), \
                    self.assertRaises(SystemExit) as cm:
                reembed.main(["--src", "a", "--dst", "b", "--batch", bad])
            self.assertEqual(cm.exception.code, 2)
            sync.assert_not_called()

    def test_help_works_without_docstrings(self):
        r = _run("from app import reembed; reembed.main(['--help'])", flags=("-OO",))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--batch", r.stdout)


if __name__ == "__main__":
    unittest.main()
