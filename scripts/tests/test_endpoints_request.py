"""scripts/test_endpoints.py's _request keeps a real status when a JSON body doesn't parse
(pack-agent-composer-3859c41fb6). Stdlib only: python3 -m unittest discover -s scripts/tests"""

import http.server
import importlib.util
import os
import threading
import unittest
import unittest.mock
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("endpoints_request", SCRIPTS / "test_endpoints.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _BadJson(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = b"<html>not json</html>"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


class MalformedJsonTests(unittest.TestCase):
    def test_a_2xx_with_malformed_json_keeps_its_status(self) -> None:
        server = http.server.HTTPServer(("127.0.0.1", 0), _BadJson)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with unittest.mock.patch.dict(os.environ, {"no_proxy": "*", "NO_PROXY": "*"}):
            status, body = _load()._request(f"http://127.0.0.1:{server.server_address[1]}/health")
        self.assertEqual(status, 200)
        self.assertEqual(body, "<html>not json</html>")



class _Recorder(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def do_GET(self) -> None:
        type(self).seen.append(self.headers.get("Authorization"))
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args) -> None:
        pass


class CrossOriginRedirectTests(unittest.TestCase):
    """pack-agent-composer-6c23642fb3: a redirect to another origin must not carry the API key there."""

    def _serve(self, handler):
        server = http.server.HTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_the_authorization_header_never_reaches_another_origin(self) -> None:
        # pack-agent-composer-848f4996ff: follow the redirect so the other origin is actually
        # reached; asserting a raw 302 never exercised the header check.
        _Recorder.seen = []
        other = self._serve(_Recorder)

        class _Away(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(302)
                self.send_header("Location", f"{other}/collect")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args) -> None:
                pass

        base = self._serve(_Away)
        with unittest.mock.patch.dict(os.environ, {"no_proxy": "*", "NO_PROXY": "*"}):
            status, _ = _load()._request(f"{base}/health", headers={"Authorization": "Bearer k"})
        self.assertEqual(status, 200)
        self.assertEqual(_Recorder.seen, [None])

    def test_all_credential_headers_are_stripped_on_cross_origin_redirect(self) -> None:
        recorded: list[dict[str, str]] = []

        class _HeaderRecorder(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                recorded.append({k.lower(): v for k, v in self.headers.items()})
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args) -> None:
                pass

        other = self._serve(_HeaderRecorder)

        class _Away(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(302)
                self.send_header("Location", f"{other}/collect")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args) -> None:
                pass

        base = self._serve(_Away)
        sent = {
            "Authorization": "Bearer k",
            "X-API-Key": "secret-1",
            "Api-Key": "secret-2",
            "Cookie": "session=secret-3",
            "X-API-Token": "secret-4",
            "Accept": "application/json",
        }
        with unittest.mock.patch.dict(os.environ, {"no_proxy": "*", "NO_PROXY": "*"}):
            status, _ = _load()._request(f"{base}/health", headers=sent)
        self.assertEqual(status, 200)
        self.assertEqual(len(recorded), 1)
        seen = recorded[0]
        for leaked in ("authorization", "x-api-key", "api-key", "cookie", "x-api-token"):
            self.assertNotIn(leaked, seen)
        self.assertEqual(seen.get("accept"), "application/json")



if __name__ == "__main__":
    unittest.main()
