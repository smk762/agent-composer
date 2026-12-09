"""The dev clients in scripts/ follow a redirect only to http(s). Stdlib only:

    python3 -m unittest discover -s scripts/tests

urllib's default opener follows a 3xx to ``ftp:``. Each client is pointed at a local server
that answers 302 with an ``ftp:`` Location; the FTP handler must never be asked to open it.
"""

import contextlib
import http.server
import importlib.util
import io
import os
import threading
import unittest
import unittest.mock
import urllib.error
import urllib.request
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent


def _load(filename: str):
    spec = importlib.util.spec_from_file_location(f"redirect_{filename[:-3]}", SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _RedirectToFtp(http.server.BaseHTTPRequestHandler):
    def _redirect(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(302)
        self.send_header("Location", "ftp://127.0.0.1:1/secret")
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_GET = do_POST = _redirect

    def log_message(self, *args) -> None:
        pass


class RedirectSchemeTests(unittest.TestCase):
    def setUp(self) -> None:
        server = http.server.HTTPServer(("127.0.0.1", 0), _RedirectToFtp)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_address[1]}"

        env = unittest.mock.patch.dict(os.environ, {"no_proxy": "*", "NO_PROXY": "*"})
        env.start()
        self.addCleanup(env.stop)
        ftp = unittest.mock.patch.object(
            urllib.request.FTPHandler, "ftp_open", side_effect=urllib.error.URLError("ftp opened"))
        self.ftp_open = ftp.start()
        self.addCleanup(ftp.stop)

    def test_ingest_code_post(self) -> None:
        # ingest_code follows no redirect at all: post() reports the 302.
        status, _ = _load("ingest_code.py").post(self.base, "s" * 16, {"documents": []})
        self.assertEqual(status, 302)
        self.ftp_open.assert_not_called()

    def test_example_client_call_chat(self) -> None:
        client = _load("example_tool_calling_client.py")
        with unittest.mock.patch.object(client, "CHAT_URL", f"{self.base}/chat"), \
                self.assertRaises(urllib.error.URLError):
            client.call_chat([{"role": "user", "content": "hi"}])
        self.ftp_open.assert_not_called()

    def test_endpoints_request(self) -> None:
        status, _ = _load("test_endpoints.py")._request(f"{self.base}/health")
        self.assertEqual(status, 302)  # another origin: not followed at all
        self.ftp_open.assert_not_called()

    def test_tool_calling_request(self) -> None:
        status, _ = _load("test_tool_calling.py")._request(f"{self.base}/chat", method="POST", body=b"{}")
        self.assertEqual(status, 0)
        self.ftp_open.assert_not_called()

    def test_streaming_checks(self) -> None:
        streaming = _load("test_streaming.py")
        checks = (streaming.check_basic_streaming, streaming.check_streaming_with_tools,
                  streaming.check_non_streaming_still_works)
        with unittest.mock.patch.object(streaming, "CHAT_URL", f"{self.base}/chat"):
            for check in checks:
                with self.subTest(check=check.__name__), contextlib.redirect_stdout(io.StringIO()):
                    self.assertFalse(check())
        self.ftp_open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
