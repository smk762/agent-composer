"""scripts/example_tool_calling_client.py: call_chat opens only http(s) URLs, keeps the API key
off plain http to remote hosts and off cross-origin redirects. Stdlib only:

    python3 -m unittest discover -s scripts/tests
"""

import http.server
import importlib.util
import json
import os
import threading
import unittest
import unittest.mock
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "example_tool_calling_client",
    Path(__file__).resolve().parent.parent / "example_tool_calling_client.py",
)
client = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(client)


class CallChatSchemeTests(unittest.TestCase):
    def test_non_http_url_is_refused_before_opening(self) -> None:
        # urllib's default opener also opens file:, ftp: and data:.
        with unittest.mock.patch.object(client.urllib.request.OpenerDirector, "open") as opened:
            for bad in ("file:///etc/passwd", "ftp://host/chat"):
                with self.subTest(url=bad), unittest.mock.patch.object(client, "CHAT_URL", bad), \
                        self.assertRaises(ValueError):
                    client.call_chat([{"role": "user", "content": "hi"}])
            opened.assert_not_called()


class ApiKeyTransportTests(unittest.TestCase):
    # pack-agent-composer-3975ad915c: the bearer key is a long-lived credential.
    def _call(self, url: str, env: dict):
        with unittest.mock.patch.object(client, "CHAT_URL", url), \
                unittest.mock.patch.object(client, "API_KEY", "k-secret"), \
                unittest.mock.patch.dict(os.environ, env, clear=True), \
                unittest.mock.patch.object(client.urllib.request.OpenerDirector, "open") as opened:
            opened.return_value.__enter__.return_value.read.return_value = b"{}"
            client.call_chat([{"role": "user", "content": "hi"}])
            return opened

    def test_key_over_plain_http_to_a_remote_host_is_refused(self) -> None:
        for url in ("http://192.168.1.10:9150/chat", "http://chat.lan/chat"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                self._call(url, {})

    def test_loopback_https_or_explicit_opt_in_is_allowed(self) -> None:
        for url, env in (("http://127.0.0.1:9150/chat", {}), ("http://localhost:9150/chat", {}),
                         ("https://chat.example/chat", {}),
                         ("http://192.168.1.10:9150/chat", {"CHAT_ALLOW_INSECURE_HTTP": "1"})):
            with self.subTest(url=url):
                self._call(url, env).assert_called_once()


class _Recorder(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def _answer(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        type(self).seen.append(self.headers.get("Authorization"))
        body = json.dumps({"choices": []}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = _answer

    def log_message(self, *args) -> None:
        pass


class CrossOriginRedirectTests(unittest.TestCase):
    # pack-agent-composer-268d33a266: urllib copies Authorization onto a redirect to any host.
    def _serve(self, handler) -> str:
        server = http.server.HTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_key_does_not_follow_a_redirect_to_another_origin(self) -> None:
        _Recorder.seen = []
        other = self._serve(_Recorder)

        class Redirect(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(302)
                self.send_header("Location", f"{other}/steal")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args) -> None:
                pass

        start = self._serve(Redirect)
        with unittest.mock.patch.dict(os.environ, {"no_proxy": "*", "NO_PROXY": "*"}), \
                unittest.mock.patch.object(client, "CHAT_URL", f"{start}/chat"), \
                unittest.mock.patch.object(client, "API_KEY", "k-secret"), \
                self.assertRaises(client.urllib.error.HTTPError):
            client.call_chat([{"role": "user", "content": "hi"}])
        self.assertEqual(_Recorder.seen, [])

    def test_a_same_origin_redirect_is_still_followed(self) -> None:
        _Recorder.seen = []

        class SameOrigin(_Recorder):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(302)
                self.send_header("Location", "/moved")
                self.send_header("Content-Length", "0")
                self.end_headers()

        start = self._serve(SameOrigin)
        with unittest.mock.patch.dict(os.environ, {"no_proxy": "*", "NO_PROXY": "*"}), \
                unittest.mock.patch.object(client, "CHAT_URL", f"{start}/chat"), \
                unittest.mock.patch.object(client, "API_KEY", "k-secret"):
            self.assertEqual(client.call_chat([{"role": "user", "content": "hi"}]), {"choices": []})
        self.assertEqual(_Recorder.seen, ["Bearer k-secret"])


if __name__ == "__main__":
    unittest.main()
