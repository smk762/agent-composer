"""stream_ollama_chat's StreamError text reaches the client as an SSE error, so it carries no
upstream body or exception text; those go to the log. No network."""

import asyncio
import unittest

import httpx

from app.streaming import StreamError, stream_ollama_chat

SECRET_BODY = "error loading model /root/.ollama/models/blobs/sha256-abc on host gpu-node-7:11434"


def _collect(handler):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return [c async for c in stream_ollama_chat("http://ollama.internal:11434", {}, "m", client=client)]

    return asyncio.run(go())


class StreamErrorTextTests(unittest.TestCase):
    def test_upstream_error_body_is_logged_not_raised(self) -> None:
        with self.assertLogs("rag-chat.stream", "ERROR") as logs, self.assertRaises(StreamError) as cm:
            _collect(lambda req: httpx.Response(500, text=SECRET_BODY))
        self.assertNotIn("sha256-abc", str(cm.exception))
        self.assertIn("500", str(cm.exception))
        self.assertIn("sha256-abc", "\n".join(logs.output))

    def test_transport_error_text_is_logged_not_raised(self) -> None:
        def unreachable(req):
            raise httpx.ConnectError("connection refused by ollama.internal:11434")

        with self.assertLogs("rag-chat.stream", "ERROR") as logs, self.assertRaises(StreamError) as cm:
            _collect(unreachable)
        self.assertNotIn("ollama.internal", str(cm.exception))
        self.assertIn("ollama.internal", "\n".join(logs.output))

    def test_non_dict_json_lines_do_not_abort_stream(self) -> None:
        body = "\n".join([
            '{"message": {"content": "hello "}, "done": false}',
            '"keepalive"',
            '123',
            'null',
            '["array", "chunk"]',
            '{"message": {"content": "world"}, "done": false}',
            '{"message": {}, "done": true}',
        ]) + "\n"
        chunks = _collect(lambda req: httpx.Response(200, text=body))
        contents = [
            c.choices[0].delta.content
            for c in chunks
            if c.choices and c.choices[0].delta.content
        ]
        self.assertEqual(contents, ["hello ", "world"])
        self.assertEqual(chunks[-1].choices[0].finish_reason, "stop")

    def test_null_message_does_not_abort_stream(self) -> None:
        body = "\n".join([
            '{"message": {"content": "part1"}, "done": false}',
            '{"message": null, "done": false}',
            '{"message": {"content": " part2"}, "done": false}',
            '{"message": null, "done": true}',
        ]) + "\n"
        chunks = _collect(lambda req: httpx.Response(200, text=body))
        contents = [
            c.choices[0].delta.content
            for c in chunks
            if c.choices and c.choices[0].delta.content
        ]
        self.assertEqual(contents, ["part1", " part2"])
        self.assertEqual(chunks[-1].choices[0].finish_reason, "stop")


if __name__ == "__main__":
    unittest.main()
