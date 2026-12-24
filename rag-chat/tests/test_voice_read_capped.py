"""voice._read_capped: a Content-Length that isn't plain ASCII digits is ignored, never a crash
(pack-agent-composer-36323b6b17). The body cap still applies."""

import asyncio
import gzip
import unittest

import httpx

from app.routers import voice


def _response(length: str, body: bytes) -> httpx.Response:
    return httpx.Response(200, headers=[(b"content-length", length.encode("latin-1"))], stream=httpx.ByteStream(body))


class ReadCappedTests(unittest.TestCase):
    def test_a_non_ascii_digit_length_is_treated_as_undeclared(self) -> None:
        self.assertEqual(asyncio.run(voice._read_capped(_response("²", b"ab"), 10)), b"ab")
        with self.assertRaises(voice._TooLarge):
            asyncio.run(voice._read_capped(_response("²", b"x" * 11), 10))

    def test_a_declared_length_over_the_cap_is_refused_up_front(self) -> None:
        with self.assertRaises(voice._TooLarge):
            asyncio.run(voice._read_capped(_response("11", b""), 10))

    def test_a_compressed_body_whose_decoded_size_fits_is_not_refused(self) -> None:
        # Content-Length counts wire bytes; the cap counts decoded bytes. A gzip body whose
        # compressed length is over the cap but whose decoded body fits must be read, not refused.
        decoded = b"hello"
        wire = gzip.compress(decoded)
        cap = len(wire) - 1
        self.assertLess(len(decoded), cap)
        resp = httpx.Response(
            200,
            headers=[(b"content-encoding", b"gzip"), (b"content-length", str(len(wire)).encode("latin-1"))],
            stream=httpx.ByteStream(wire),
        )
        self.assertEqual(asyncio.run(voice._read_capped(resp, cap)), decoded)


if __name__ == "__main__":
    unittest.main()
