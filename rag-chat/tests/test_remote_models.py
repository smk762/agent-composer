"""OLLAMA_REMOTE_MODELS (models only another node's Ollama has) and OLLAMA_NO_THINK_MODELS."""

import contextlib
import importlib.util
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from app import config
from app.repair import multi_model
from app.routers import chat, pipeline
from tests.test_chat_model_fallback import AUTH, FakeDB
from app.models.schemas import ChatRequest, Msg

REMOTE = "big:35b"
real_async_client = httpx.AsyncClient


def load_config(**env):
    """A fresh copy of app.config under *env*, leaving the imported one alone."""
    with patch.dict(os.environ, env):
        spec = importlib.util.spec_from_file_location("config_under_test", Path(config.__file__))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class ConfigTests(unittest.TestCase):
    def test_remote_models_need_the_broker(self) -> None:
        names = f" {REMOTE}, ,other:1b"
        on = load_config(ARGUS_GPU_COORDINATOR="broker", OLLAMA_REMOTE_MODELS=names)
        off = load_config(ARGUS_GPU_COORDINATOR="none", OLLAMA_REMOTE_MODELS=names)
        self.assertEqual(on.OLLAMA_REMOTE_MODELS, [REMOTE, "other:1b"])
        self.assertEqual(off.OLLAMA_REMOTE_MODELS, [])

    def test_think_is_sent_only_for_the_named_models(self) -> None:
        cfg = load_config(OLLAMA_NO_THINK_MODELS=REMOTE)
        self.assertEqual(cfg.ollama_think(REMOTE), {"think": False})
        self.assertEqual(cfg.ollama_think("big:8b"), {})
        self.assertEqual(load_config(OLLAMA_NO_THINK_MODELS="").ollama_think(REMOTE), {})


class RemoteModelTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        async def tags():
            return ["big:8b", "nomic-embed-text:latest"]

        for p in (patch.object(chat, "_ollama_tag_names", tags),
                  patch.object(chat, "OLLAMA_REMOTE_MODELS", [REMOTE, "big:8b"])):
            p.start()
            self.addCleanup(p.stop)

    async def test_models_lists_remote_ones_once(self) -> None:
        self.assertEqual(await chat.list_models(), {"models": ["big:8b", REMOTE]})

    async def test_a_remote_model_is_not_swapped_for_a_local_tag(self) -> None:
        self.assertEqual(await chat._resolve_model(REMOTE), REMOTE)
        with patch.object(chat, "OLLAMA_REMOTE_MODELS", []):
            self.assertEqual(await chat._resolve_model(REMOTE), "big:8b")


class NoThinkPayloadTests(unittest.IsolatedAsyncioTestCase):
    """Every route that generates text sends think: false for a named model, and nothing for others."""

    def setUp(self) -> None:
        self.sent: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content or b"{}")
            if request.url.path == "/api/show":
                return httpx.Response(200, json={})
            self.sent.append(body)
            return httpx.Response(200, json={"message": {"content": "hi"}, "response": "hi", "done": True})

        def client(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return real_async_client(*args, **kwargs)

        @contextlib.asynccontextmanager
        async def lease(*a, **kw):
            yield "http://node.test"

        async def same(m):
            return m

        async def nothing(*a, **kw):
            return None

        for p in (patch("httpx.AsyncClient", client), patch.object(config, "OLLAMA_NO_THINK_MODELS", {REMOTE}),
                  patch.object(chat, "ollama_lease", lease), patch.object(pipeline, "ollama_lease", lease),
                  patch.object(multi_model, "ollama_lease", lease), patch.object(chat, "_resolve_model", same),
                  patch.object(chat, "rag_context_for", nothing), patch.object(chat, "CHAT_HISTORY_MAX_MSGS", 0),
                  patch.object(chat, "SessionLocal", lambda: FakeDB()),
                  patch.object(chat, "_save_stream_turn_detached", nothing)):
            p.start()
            self.addCleanup(p.stop)

    async def _send_all(self, model: str) -> list[dict]:
        self.sent.clear()
        for stream in (False, True):
            req = ChatRequest(messages=[Msg(role="user", content="hi")], stream=stream, model=model)
            out = await chat.chat(req, AUTH, FakeDB())
            if stream:
                [e async for e in out.body_iterator]
        await pipeline._ollama_generate(model, "s", "p")
        [t async for t in pipeline._ollama_stream(model, "s", "p")]
        await multi_model._generate("p", model, "s")
        return list(self.sent)

    async def test_named_model(self) -> None:
        self.assertEqual([b.get("think") for b in await self._send_all(REMOTE)], [False] * 5)

    async def test_other_models_keep_their_default(self) -> None:
        sent = await self._send_all("big:8b")
        self.assertEqual(len(sent), 5)
        self.assertFalse([b for b in sent if "think" in b])


if __name__ == "__main__":
    unittest.main()
