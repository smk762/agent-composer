"""Replicate: strict size/n validation, abandoned predictions cancelled, no invented duration."""

import asyncio
import contextlib
import unittest
from unittest import mock

from app.providers import replicate


PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 24
MP4 = b"\0\0\0\x18ftypisom" + b"\0" * 20  # the same length as PNG


class _Resp:
    def __init__(self, payload=None, content=b"vid"):
        self._payload = payload or {}
        self.content = content
        self.headers = {"content-type": "video/mp4"}

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload

    async def aiter_bytes(self):
        for i in range(0, len(self.content), 8):
            yield self.content[i:i + 8]


class _Client:
    calls: list = []
    status = "starting"
    output: object = "https://replicate.delivery/v.mp4"
    content = PNG

    def __init__(self, *a, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None, **kw):
        _Client.calls.append(("POST", url, json))
        return _Resp({"id": "pred-1"})

    @contextlib.asynccontextmanager
    async def stream(self, method, url, **kw):
        _Client.calls.append((method, str(url), None))
        yield _Resp(content=_Client.content)

    async def get(self, url, **kw):
        url = str(url)
        _Client.calls.append(("GET", url, None))
        if "/predictions/" in url:
            return _Resp({"status": _Client.status, "output": _Client.output})
        return _Resp()


class ReplicateFixTests(unittest.TestCase):
    def setUp(self):
        _Client.calls = []
        _Client.status = "starting"
        _Client.output = "https://replicate.delivery/v.mp4"
        _Client.content = PNG
        for p in (
            mock.patch.object(replicate.httpx, "AsyncClient", _Client),
            mock.patch.object(replicate, "_POLL_INTERVAL", 0),
            mock.patch.object(replicate, "_MAX_POLLS", 2),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.provider = replicate.ReplicateProvider(api_key="k")

    def test_malformed_size_is_a_lookup_error_before_any_call(self):
        for size in ("1024x", "large", "x768", "1024x768x2", "0x0"):
            with self.assertRaises(LookupError, msg=size):
                asyncio.run(self.provider.generate_image("a cat", size=size))
        self.assertEqual(_Client.calls, [])

    def test_uppercase_x_and_square_sizes_parse(self):
        _Client.status = "succeeded"
        asyncio.run(self.provider.generate_image("a cat", size="1024X768"))
        body = _Client.calls[0][2]["input"]
        self.assertEqual((body["width"], body["height"]), (1024, 768))

    def test_n_out_of_range_is_refused(self):
        for n in (0, -2, 5):
            with self.assertRaises(LookupError, msg=n):
                asyncio.run(self.provider.generate_image("a cat", n=n))
        self.assertEqual(_Client.calls, [])

    def test_timed_out_prediction_is_cancelled(self):
        with self.assertRaises(TimeoutError):
            asyncio.run(self.provider.generate_video("a cat"))
        self.assertIn(("POST", f"{replicate._API_BASE}/predictions/pred-1/cancel", None), _Client.calls)

    def test_video_duration_is_not_invented(self):
        _Client.status, _Client.content = "succeeded", MP4
        result = asyncio.run(self.provider.generate_video("a cat", duration=9))
        self.assertIsNone(result.media[0].duration_seconds)

    def _generate(self, output) -> list:
        """Run both kinds on a model that answered *output*; the URLs downloaded."""
        _Client.status, _Client.output, _Client.calls = "succeeded", output, []
        for generate, _Client.content in ((self.provider.generate_image, PNG), (self.provider.generate_video, MP4)):
            asyncio.run(generate("a cat", model="someone/their-model"))
        return [url for method, url, _ in _Client.calls if method == "GET" and "/predictions/" not in url]

    def test_an_output_off_replicates_file_host_is_never_fetched(self):
        # Any owner/name model can be run, so its output can be any string: an internal or metadata address too.
        for output in (
            "http://169.254.169.254/latest/meta-data/",
            "http://qdrant:6333/collections",
            "http://replicate.delivery/a.png",
            "https://replicate.delivery:6333/a.png",
            "https://replicate.delivery@10.0.0.1/a.png",
            "https://evilreplicate.delivery/a.png",
            "https://replicate.delivery.evil.example/a.png",
            ["https://127.0.0.1/a.png"],
            "not a url",
            {"image": "https://replicate.delivery/a.png"},
        ):
            for generate in (self.provider.generate_image, self.provider.generate_video):
                with self.subTest(output=output, kind=generate.__name__):
                    _Client.status, _Client.output, _Client.calls = "succeeded", output, []
                    with self.assertRaises(RuntimeError):
                        asyncio.run(generate("a cat", model="someone/their-model"))
                    self.assertEqual([u for _, u, _ in _Client.calls if not u.startswith(replicate._API_BASE)], [])

    def test_outputs_on_replicates_file_host_are_downloaded(self):
        for url in ("https://replicate.delivery/a.png", "https://pbxt.replicate.delivery/x/a.png"):
            with self.subTest(url=url):
                self.assertEqual(self._generate([url]), [url, url])

    def test_an_image_is_typed_by_its_bytes_and_anything_else_is_refused(self):
        _Client.status = "succeeded"
        for content, mime in ((PNG, "image/png"), (b"\xff\xd8\xff\xe0", "image/jpeg"), (b"RIFF\0\0\0\0WEBPVP8 ", "image/webp"),
                              (b"GIF89a", "image/gif"), (b"\0\0\0\x1cftypavif", "image/avif")):
            with self.subTest(mime=mime):
                _Client.content = content
                self.assertEqual(asyncio.run(self.provider.generate_image("a cat")).media[0].mime_type, mime)
        for content in (b"<!doctype html><script>x()</script>", b"<svg xmlns='http://www.w3.org/2000/svg'/>", b""):
            with self.subTest(content=content):
                _Client.content = content
                with self.assertRaises(RuntimeError):
                    asyncio.run(self.provider.generate_image("a cat"))

    def test_a_video_is_typed_by_its_bytes_and_anything_else_is_refused(self):
        _Client.status = "succeeded"
        for content, mime, ext in (
            (MP4, "video/mp4", ".mp4"),
            (b"\0\0\0\x14ftypqt  ", "video/quicktime", ".mov"),
            (b"\x1a\x45\xdf\xa3\x9f\x42\x82\x84webm", "video/webm", ".webm"),
            (b"GIF89a", "image/gif", ".gif"),
        ):
            with self.subTest(mime=mime):
                _Client.content = content
                media = asyncio.run(self.provider.generate_video("a cat")).media[0]
                self.assertEqual(media.mime_type, mime)
                self.assertTrue(media.filename.endswith(ext), media.filename)
        for content in (PNG, b"<!doctype html>", b"\0\0\0\x1cftypavif", b"\x1a\x45\xdf\xa3\x42\x82\x88matroska", b""):
            with self.subTest(content=content):
                _Client.content = content
                with self.assertRaises(RuntimeError):
                    asyncio.run(self.provider.generate_video("a cat"))

    def test_an_iso_media_output_is_a_video_only_under_a_video_brand(self):
        _Client.status = "succeeded"
        for brand in (b"isom", b"iso6", b"mp42", b"avc1", b"dash", b"M4V ", b"3gp5", b"3g2a"):
            with self.subTest(brand=brand):
                _Client.content = b"\0\0\0\x14ftyp" + brand
                self.assertEqual(asyncio.run(self.provider.generate_video("a cat")).media[0].mime_type, "video/mp4")
        # HEIF stills and sequences, audio, Canon raw, and a brand nobody listed
        for brand in (b"heim", b"heis", b"hevc", b"hevx", b"M4A ", b"M4B ", b"crx ", b"zzzz", b""):
            with self.subTest(brand=brand):
                _Client.content = b"\0\0\0\x14ftyp" + brand
                with self.assertRaises(RuntimeError):
                    asyncio.run(self.provider.generate_video("a cat"))

    def test_the_files_of_a_prediction_are_bounded(self):
        _Client.status, url = "succeeded", "https://replicate.delivery/a.png"
        for generate, _Client.content in ((self.provider.generate_image, PNG), (self.provider.generate_video, MP4)):
            with self.subTest(kind=generate.__name__), mock.patch.object(replicate, "_MAX_OUTPUT_BYTES", 2 * len(PNG), create=True):
                _Client.output = [url, url]
                self.assertEqual(len(asyncio.run(generate("a cat")).media), 2)
                for output in ([url] * 3, [url] * 5):  # too many bytes in all, too many files
                    _Client.output = output
                    with self.assertRaises(RuntimeError):
                        asyncio.run(generate("a cat"))


if __name__ == "__main__":
    unittest.main()
