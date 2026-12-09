"""scripts/example_tool_calling_client.py: call_chat opens only http(s) URLs. Stdlib only:

    python3 -m unittest discover -s scripts/tests
"""

import importlib.util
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


if __name__ == "__main__":
    unittest.main()
