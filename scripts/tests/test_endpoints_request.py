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


class CrossOriginRedirectTests(unittest.TestCase):
    """pack-agent-composer-6c23642fb3: a redirect to another origin must not carry the API key there."""

    def setUp(self) -> None:
        env = unittest.mock.patch.dict(os.environ, {"no_proxy": "*", "NO_PROXY": "*"})
        env.start()
        self.addCleanup(env.stop)

    def _serve(self, location: str | None = None):
        """A server answering 200 and recording each request's headers; ``/away`` redirects to *location*."""
        seen: list[dict[str, str]] = []

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if location and self.path == "/away":
                    self.send_response(302)
                    self.send_header("Location", location)
                else:
                    seen.append({k.lower(): v for k, v in self.headers.items()})
                    self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args) -> None:
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}", seen

    def test_a_cross_origin_redirect_is_not_followed(self) -> None:
        other, seen = self._serve()
        base, _ = self._serve(f"{other}/collect")
        status, _ = _load()._request(f"{base}/away", headers={"Authorization": "Bearer k", "X-API-Key": "s"})
        self.assertEqual(status, 302)
        self.assertEqual(seen, [])

    def test_opener_level_credentials_never_reach_another_origin(self) -> None:
        # pack-agent-composer-58ed919daf: addheaders are put on the redirected request after redirect_request.
        other, seen = self._serve()
        base, _ = self._serve(f"{other}/collect")
        module = _load()
        opener = module._http_opener()
        opener.addheaders = [("X-API-Key", "secret")]
        with unittest.mock.patch.object(module, "_http_opener", return_value=opener):
            status, _ = module._request(f"{base}/away")
        self.assertEqual(status, 302)
        self.assertEqual(seen, [])

    def test_a_same_origin_redirect_is_followed_with_its_headers(self) -> None:
        base, seen = self._serve("/health")
        status, _ = _load()._request(f"{base}/away", headers={"Authorization": "Bearer k"})
        self.assertEqual(status, 200)
        self.assertEqual([h.get("authorization") for h in seen], ["Bearer k"])


if __name__ == "__main__":
    unittest.main()
