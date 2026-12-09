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


if __name__ == "__main__":
    unittest.main()
