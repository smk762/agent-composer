"""text_embed_lease: one lease per run of embeddings, reused only for the same model."""

import contextlib
import unittest
from unittest.mock import patch

from app import embeddings


class TextEmbedLeaseTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.leased = []

        @contextlib.asynccontextmanager
        async def fake_lease(model, **kw):
            self.leased.append(model)
            yield f"http://ollama-{model}:11434"

        p = patch.object(embeddings, "ollama_lease", fake_lease)
        p.start()
        self.addCleanup(p.stop)

    async def test_a_nested_run_for_the_same_model_reuses_the_lease(self) -> None:
        async with embeddings.text_embed_lease("emb-a"), embeddings.text_embed_lease("emb-a"):
            self.assertEqual(embeddings._lease_url.get(), "http://ollama-emb-a:11434")
        self.assertEqual(self.leased, ["emb-a"])
        self.assertIsNone(embeddings._lease_url.get())

    # pack-agent-composer-9b8f53f655
    async def test_another_models_lease_is_not_reused(self) -> None:
        async with embeddings.text_embed_lease("emb-a"):
            async with embeddings.text_embed_lease("emb-b"):
                self.assertEqual(embeddings._lease_url.get(), "http://ollama-emb-b:11434")
            self.assertEqual(embeddings._lease_url.get(), "http://ollama-emb-a:11434")
        self.assertEqual(self.leased, ["emb-a", "emb-b"])


if __name__ == "__main__":
    unittest.main()
