"""scripts/ingest_code.py: file discovery under --root. Stdlib only:

    python3 -m unittest discover -s scripts/tests
"""

import contextlib
import http.server
import importlib.util
import io
import os
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location("ingest_code", Path(__file__).resolve().parent.parent / "ingest_code.py")
ingest_code = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ingest_code)


class SourceFilesTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="ingest-code-test-"))
        self.real = tmp / "real"
        (self.real / "src").mkdir(parents=True)
        (self.real / "src" / "a.py").write_text("x = 1\n")
        (self.real / "node_modules").mkdir()
        (self.real / "node_modules" / "b.py").write_text("y = 2\n")
        (tmp / "shared").mkdir()
        (tmp / "shared" / "c.py").write_text("z = 3\n")
        self.link = tmp / "link"
        self.link.symlink_to(self.real, target_is_directory=True)
        self.tmp = tmp

    def test_root_through_a_symlink(self) -> None:
        files = ingest_code.source_files(self.link, ["."], {".py"})
        self.assertEqual(files, [self.real.resolve() / "src" / "a.py"])

    def test_relative_root(self) -> None:
        cwd = os.getcwd()
        os.chdir(self.tmp)
        try:
            files = ingest_code.source_files(Path("real"), ["src"], {".py"})
        finally:
            os.chdir(cwd)
        self.assertEqual(files, [self.real.resolve() / "src" / "a.py"])

    def test_dir_outside_root_is_refused_clearly(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside --root"):
            ingest_code.source_files(self.real, ["../shared"], {".py"})

    def test_main_reports_outside_dir_without_a_traceback(self) -> None:
        self.assertEqual(ingest_code.main(["--root", str(self.real), "--dry-run", "../shared"]), 2)


class ArgsTests(unittest.TestCase):
    def test_exts_are_stripped_before_the_dot(self) -> None:
        self.assertEqual(ingest_code.parse_exts("py, md ,.ts,,"), {".py", ".md", ".ts"})

    def test_batch_below_one_is_rejected(self) -> None:
        for bad in ("0", "-3"):
            with self.subTest(batch=bad), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as cm:
                ingest_code.main(["--batch", bad, "--dry-run"])
            self.assertEqual(cm.exception.code, 2)


class UrlSchemeTests(unittest.TestCase):
    def test_non_http_url_is_rejected(self) -> None:
        for bad in ("file:///etc/passwd", "ftp://host/x", "127.0.0.1:9050"):
            with self.subTest(url=bad), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as cm:
                ingest_code.main(["--url", bad, "--dry-run"])
            self.assertEqual(cm.exception.code, 2)

    def test_http_and_https_are_accepted(self) -> None:
        for good in ("http://127.0.0.1:9050", "https://ingest.example"):
            self.assertEqual(ingest_code.http_url(good), good)

    def test_post_refuses_a_non_http_url(self) -> None:
        # post() checks the scheme itself, not only --url: urllib would open file:// too.
        with unittest.mock.patch.object(ingest_code.urllib.request.OpenerDirector, "open") as opened:
            for bad in ("file:///etc/passwd", "ftp://host/x"):
                with self.subTest(url=bad), self.assertRaises(ValueError):
                    ingest_code.post(bad, "s" * 16, {"documents": []})
            opened.assert_not_called()


class RedirectTests(unittest.TestCase):
    # pack-agent-composer-aa3cfd0761: urllib copies X-Signature/X-Nonce onto a redirect to any host.
    def setUp(self) -> None:
        env = unittest.mock.patch.dict(os.environ, {"no_proxy": "*", "NO_PROXY": "*"})
        env.start()
        self.addCleanup(env.stop)

    def _serve(self, handler) -> str:
        server = http.server.HTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def test_a_redirect_is_not_followed_with_the_signed_headers(self) -> None:
        seen = []

        class Other(http.server.BaseHTTPRequestHandler):
            def _record(self) -> None:
                seen.append(dict(self.headers))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")

            do_GET = do_POST = _record

            def log_message(self, *args) -> None:
                pass

        other = self._serve(Other)

        class Redirect(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(302)
                self.send_header("Location", f"{other}/elsewhere")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args) -> None:
                pass

        status, _ = ingest_code.post(self._serve(Redirect), "s" * 16, {"documents": []})
        self.assertEqual(status, 302)
        self.assertEqual(seen, [], "the signed headers reached the redirect target")


class PlaintextWarningTests(unittest.TestCase):
    # pack-agent-composer-59e587608d: plain http off the host sends the files in clear.
    def _stderr(self, url: str) -> str:
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.py").write_text("x = 1\n")
            with unittest.mock.patch.object(ingest_code, "shared_secret", return_value="s" * 16), \
                    unittest.mock.patch.object(ingest_code, "post", return_value=(200, {"upserted": 1})) as post, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                self.assertEqual(ingest_code.main(["--root", tmp, "--url", url]), 0)
            post.assert_called_once()  # a warning, not a refusal: rag-ingest serves only http
        return err.getvalue()

    def test_plain_http_to_a_remote_host_warns(self) -> None:
        for url in ("http://192.168.1.10:9050", "http://ingest.lan:9050"):
            with self.subTest(url=url):
                self.assertIn("plain http", self._stderr(url))

    def test_loopback_or_https_is_quiet(self) -> None:
        for url in ("http://127.0.0.1:9050", "http://localhost:9050", "http://[::1]:9050", "https://ingest.example"):
            with self.subTest(url=url):
                self.assertNotIn("plain http", self._stderr(url))


class GitTimeoutTests(unittest.TestCase):
    # pack-agent-composer-da7055573c: git rev-parse must run with a timeout and handle TimeoutExpired.
    def test_git_rev_parse_passes_timeout_and_survives_expiry(self) -> None:
        import subprocess

        seen_kwargs: list[dict] = []

        def fake_check_output(cmd, **kwargs):
            seen_kwargs.append(kwargs)
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 0))

        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.py").write_text("x = 1\n")
            with unittest.mock.patch.object(ingest_code.subprocess, "check_output", side_effect=fake_check_output), \
                    unittest.mock.patch.object(ingest_code, "shared_secret", return_value="s" * 16), \
                    unittest.mock.patch.object(ingest_code, "post", return_value=(200, {"upserted": 1})) as post, \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = ingest_code.main(["--root", tmp, "--url", "http://127.0.0.1:9050"])
            self.assertEqual(rc, 0)
            post.assert_called_once()
        self.assertEqual(len(seen_kwargs), 1)
        self.assertIsNotNone(seen_kwargs[0].get("timeout"))
        self.assertGreater(seen_kwargs[0]["timeout"], 0)


class SharedSecretTests(unittest.TestCase):
    def _secret(self, env_text: str | None, environ: dict) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            if env_text is not None:
                Path(tmp, ".env").write_text(env_text)
            with unittest.mock.patch.object(ingest_code, "HERE", Path(tmp)), \
                    unittest.mock.patch.dict(os.environ, environ, clear=True):
                return ingest_code.shared_secret()

    def test_empty_value_in_dotenv_exits(self) -> None:
        # An HMAC keyed with "" can be forged by anyone.
        for line in ("INGEST_SHARED_SECRET=\n", "INGEST_SHARED_SECRET=''\n", 'INGEST_SHARED_SECRET=" "\n'):
            with self.subTest(line=line), self.assertRaises(SystemExit):
                self._secret(line, {})

    def test_missing_everywhere_exits(self) -> None:
        with self.assertRaises(SystemExit):
            self._secret(None, {"INGEST_SHARED_SECRET": ""})

    def test_env_then_dotenv(self) -> None:
        self.assertEqual(self._secret("INGEST_SHARED_SECRET=fromfile-0123456789-0123456789abcdef\n",
                                      {"INGEST_SHARED_SECRET": "fromenv-0123456789-0123456789abcdef"}), "fromenv-0123456789-0123456789abcdef")
        self.assertEqual(self._secret("INGEST_SHARED_SECRET='fromfile-0123456789-0123456789abcdef'\n", {}), "fromfile-0123456789-0123456789abcdef")

    def test_blank_or_short_env_value_exits(self) -> None:
        for value in (" " * 32, "\t\n", "short", "  short-padded  ", "0123456789abcdef", "f" * 31):
            with self.subTest(value=repr(value)), self.assertRaises(SystemExit):
                self._secret(None, {"INGEST_SHARED_SECRET": value})

    def test_env_value_is_trimmed(self) -> None:
        self.assertEqual(self._secret(None, {"INGEST_SHARED_SECRET": " fromenv-0123456789-0123456789abcdef\n"}), "fromenv-0123456789-0123456789abcdef")

    def test_only_one_matching_quote_pair_is_removed(self) -> None:
        # A quote that belongs to the secret survives; mismatched quotes are kept as-is.
        self.assertEqual(self._secret("INGEST_SHARED_SECRET=\"abc-0123456789-0123456789abcdef-xyz'\"\n", {}), "abc-0123456789-0123456789abcdef-xyz'")
        self.assertEqual(self._secret("INGEST_SHARED_SECRET=abc-0123456789-0123456789abcdef-xyz'\n", {}), "abc-0123456789-0123456789abcdef-xyz'")

    def test_export_prefix_and_indent_are_understood(self) -> None:
        self.assertEqual(self._secret("  export INGEST_SHARED_SECRET=fromfile-0123456789-0123456789abcdef\n", {}), "fromfile-0123456789-0123456789abcdef")


if __name__ == "__main__":
    unittest.main()
