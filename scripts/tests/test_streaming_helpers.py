"""scripts/test_streaming.py: stream-chunk parsing helpers. Stdlib only:

    python3 -m unittest discover -s scripts/tests
"""

import importlib.util
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "streaming_smoke", Path(__file__).resolve().parent.parent / "test_streaming.py")
streaming_smoke = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(streaming_smoke)


class UrlSchemeTests(unittest.TestCase):
    def test_only_http_urls(self) -> None:
        self.assertEqual(streaming_smoke._http_url("https://chat.example"), "https://chat.example")
        for bad in ("file:///etc/passwd", "data:,x"):
            with self.subTest(url=bad), self.assertRaises(SystemExit):
                streaming_smoke._http_url(bad)


class DeltaTests(unittest.TestCase):
    def test_empty_or_missing_choices(self) -> None:
        self.assertEqual(streaming_smoke._delta({"choices": [], "usage": {}}), {})
        self.assertEqual(streaming_smoke._delta({}), {})

    def test_null_content_is_not_content(self) -> None:
        delta = streaming_smoke._delta({"choices": [{"delta": {"role": "assistant", "content": None}}]})
        self.assertIsNone(delta.get("content"))


class ToolCallMergeTests(unittest.TestCase):
    def test_fragments_merge_by_index(self) -> None:
        acc: dict = {}
        streaming_smoke._merge_tool_calls(acc, [
            {"index": 0, "id": "c1", "function": {"name": "search", "arguments": '{"q":'}}])
        streaming_smoke._merge_tool_calls(acc, [{"index": 0, "function": {"arguments": ' "x"}'}}])
        self.assertEqual(acc, {0: {"id": "c1", "name": "search", "arguments": '{"q": "x"}'}})


class NotCollectedTests(unittest.TestCase):
    def test_live_checks_are_not_test_prefixed(self) -> None:
        # pytest would collect test_* and ignore their False returns.
        self.assertFalse([n for n in vars(streaming_smoke) if n.startswith("test_")])


class StreamingBasicCheckTests(unittest.TestCase):
    def _run_with_sse(self, sse_body: bytes) -> bool:
        import contextlib
        import http.server
        import io
        import os
        import threading
        from unittest import mock

        class _SSE(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse_body)))
                self.end_headers()
                self.wfile.write(sse_body)

            def log_message(self, *args) -> None:
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), _SSE)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}/chat"
        with mock.patch.dict(os.environ, {"no_proxy": "*", "NO_PROXY": "*"}), \
                mock.patch.object(streaming_smoke, "CHAT_URL", url), \
                contextlib.redirect_stdout(io.StringIO()):
            return streaming_smoke.check_basic_streaming()

    def test_a_stream_that_ends_without_done_fails(self) -> None:
        # pack-agent-composer-f497562870: a truncated stream with content used to pass.
        truncated = b'data: {"choices": [{"delta": {"content": "1"}}]}\n'
        self.assertFalse(self._run_with_sse(truncated))
        complete = (
            b'data: {"choices": [{"delta": {"content": "1"}}]}\n'
            b'data: [DONE]\n'
        )
        self.assertTrue(self._run_with_sse(complete))


class StreamingWithToolsCheckTests(unittest.TestCase):
    def _run_with_sse(self, sse_body: bytes) -> bool:
        import contextlib
        import http.server
        import io
        import os
        import threading
        from unittest import mock

        class _SSE(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse_body)))
                self.end_headers()
                self.wfile.write(sse_body)

            def log_message(self, *args) -> None:
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), _SSE)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}/chat"
        with mock.patch.dict(os.environ, {"no_proxy": "*", "NO_PROXY": "*"}), \
                mock.patch.object(streaming_smoke, "CHAT_URL", url), \
                contextlib.redirect_stdout(io.StringIO()):
            return streaming_smoke.check_streaming_with_tools()

    def test_malformed_sse_chunk_or_error_event_fails(self) -> None:
        # pack-agent-composer-af27788fea: malformed JSON lines or error events must fail the check.
        bad_json = (
            b'data: {"choices": [{"delta": {"content": "hi"}}]}\n'
            b'data: {broken json\n'
            b'data: [DONE]\n'
        )
        self.assertFalse(self._run_with_sse(bad_json))
        err_event = (
            b'data: {"choices": [{"delta": {"content": "hi"}}]}\n'
            b'data: {"error": "upstream failed"}\n'
            b'data: [DONE]\n'
        )
        self.assertFalse(self._run_with_sse(err_event))

    def test_tool_call_arguments_and_name_are_validated(self) -> None:
        # pack-agent-composer-ad4d1aa125: invalid JSON arguments or unexpected tool names must fail.
        truncated_args = (
            b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", '
            b'"function": {"name": "search", "arguments": "{\\"q\\": "}}]}}]}\n'
            b'data: [DONE]\n'
        )
        self.assertFalse(self._run_with_sse(truncated_args))

        wrong_name = (
            b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", '
            b'"function": {"name": "delete_all", "arguments": "{\\"q\\": \\"x\\"}"}}]}}]}\n'
            b'data: [DONE]\n'
        )
        self.assertFalse(self._run_with_sse(wrong_name))

        valid_call = (
            b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", '
            b'"function": {"name": "search", "arguments": "{\\"q\\": \\"x\\"}"}}]}}]}\n'
            b'data: [DONE]\n'
        )
        self.assertTrue(self._run_with_sse(valid_call))


if __name__ == "__main__":
    unittest.main()
