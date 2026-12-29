"""scripts/archive_models.py: catalog selection and the no-download guards."""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "archive_models", Path(__file__).resolve().parent.parent / "archive_models.py"
)
archive_models = importlib.util.module_from_spec(_SPEC)
sys.modules["archive_models"] = archive_models
_SPEC.loader.exec_module(archive_models)


class CatalogTests(unittest.TestCase):
    def test_catalog_loads_and_covers_each_category(self) -> None:
        models = archive_models.load_catalog()
        categories = {model["category"] for model in models}
        self.assertEqual(categories, set(archive_models.CATEGORIES))
        self.assertIn("moonshotai/Kimi-K3.1-Pro", {model["repo"] for model in models})

    def test_practical_tier_skips_flagship_text(self) -> None:
        chosen = archive_models.select_models(
            archive_models.load_catalog(), tiers={"practical"}
        )
        repos = {model["repo"] for model in chosen}
        self.assertIn("Qwen/Qwen3-ASR-1.7B", repos)
        self.assertNotIn("moonshotai/Kimi-K3.1-Pro", repos)
        self.assertNotIn("Qwen/Qwen4-35B-A3B", repos)
        self.assertNotIn("tencent/HunyuanVideo-1.5", repos)

    def test_vram_filter_keeps_a_24gb_card_and_names_unknowns(self) -> None:
        models = archive_models.load_catalog()
        kept, unknown, over_budget = archive_models.partition_vram(models, 24)
        repos = {model["repo"] for model in kept}
        self.assertIn("Wan-AI/Wan2.2-TI2V-5B", repos)
        self.assertIn("openai/whisper-large-v3", repos)
        self.assertNotIn("Qwen/Qwen4-35B-A3B", repos)
        self.assertNotIn("moonshotai/Kimi-K3.1-Pro", repos)
        self.assertIn("tencent/Hy4", {model["repo"] for model in unknown})
        # pack-agent-composer-1efa33bb72: over-budget models used to vanish from both lists.
        self.assertEqual(len(kept) + len(unknown) + len(over_budget), len(models))
        self.assertIn("Qwen/Qwen4-35B-A3B", {model["repo"] for model in over_budget})

    def test_measured_disk_is_multiple_terabytes(self) -> None:
        total, missing = archive_models.disk_gib(archive_models.load_catalog())
        self.assertGreater(total, 3000)
        self.assertIn("tencent/Hy4", missing)
        self.assertIn("stepfun-ai/Step-5-Preview", missing)

    def test_bad_tier_rejected(self) -> None:
        with self.assertRaises(ValueError):
            archive_models.validate_model(
                {
                    "repo": "org/name",
                    "category": "text",
                    "tier": "huge",
                    "license": "Apache-2.0",
                    "why": "nope",
                }
            )

    def test_repo_must_be_org_name(self) -> None:
        with self.assertRaises(ValueError):
            archive_models.repo_parts("../secrets")

    def test_repo_that_reads_as_a_cli_option_is_refused(self) -> None:
        # pack-agent-composer-222f5fafb1: the id is a positional argument of the hf CLI.
        for repo in ("--token=x/y", "-h/name", "org/na me", "org/name\n"):
            with self.subTest(repo=repo), self.assertRaises(ValueError):
                archive_models.repo_parts(repo)
        self.assertEqual(archive_models.repo_parts("Wan-AI/Wan2.2-TI2V-5B"), ("Wan-AI", "Wan2.2-TI2V-5B"))


class GuardTests(unittest.TestCase):
    def _dest(self) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name) / "model-archive"

    def test_list_does_not_need_a_dest(self) -> None:
        self.assertEqual(archive_models.main([]), 0)

    def test_flagship_download_needs_allow_large(self) -> None:
        code = archive_models.main(
            ["--download", "--tier", "flagship", "--dest", str(self._dest())]
        )
        self.assertEqual(code, 2)

    def test_dry_run_of_a_flagship_does_not_fetch(self) -> None:
        from io import StringIO
        from contextlib import redirect_stdout

        buf = StringIO()
        dest = self._dest()
        with redirect_stdout(buf):
            code = archive_models.main(
                [
                    "--download",
                    "--dry-run",
                    "--tier",
                    "flagship",
                    "--repo",
                    "moonshotai/Kimi-K3.1-Pro",
                    "--dest",
                    str(dest),
                ]
            )
        self.assertEqual(code, 0)
        self.assertIn("moonshotai/Kimi-K3.1-Pro", buf.getvalue())
        self.assertFalse((dest / "index.json").exists())

    def test_dest_inside_the_repo_is_refused(self) -> None:
        root = Path(__file__).resolve().parents[2]
        code = archive_models.main(
            ["--download", "--dry-run", "--tier", "practical", "--dest", str(root / "model-archive")]
        )
        self.assertEqual(code, 2)

    def test_dry_run_outside_the_repo_plans_practical_models(self) -> None:
        from io import StringIO
        from contextlib import redirect_stdout

        buf = StringIO()
        dest = self._dest()
        with redirect_stdout(buf):
            code = archive_models.main(
                ["--download", "--dry-run", "--tier", "practical", "--dest", str(dest)]
            )
        self.assertEqual(code, 0)
        text = buf.getvalue()
        self.assertIn("Qwen/Qwen3-ASR-1.7B", text)
        self.assertNotIn("moonshotai/Kimi-K3.1-Pro", text)
        self.assertFalse((dest / "index.json").exists())

    def test_download_with_vram_and_no_tier_stays_practical(self) -> None:
        # pack-agent-composer-d5f339f502: --vram used to switch the practical-only default off.
        from io import StringIO
        from contextlib import redirect_stderr, redirect_stdout

        buf = StringIO()
        with redirect_stdout(buf), redirect_stderr(StringIO()):
            code = archive_models.main(
                ["--download", "--dry-run", "--vram", "100000", "--dest", str(self._dest())]
            )
        self.assertEqual(code, 0)
        self.assertIn("Qwen/Qwen3-ASR-1.7B", buf.getvalue())
        self.assertNotIn("moonshotai/Kimi-K3.1-Pro", buf.getvalue())

    def test_a_blank_filter_is_refused_not_ignored(self) -> None:
        # pack-agent-composer-fd389fb298: a filter naming nothing used to select everything.
        from io import StringIO
        from contextlib import redirect_stderr, redirect_stdout

        for args in (["--tier", ","], ["--category", " "], ["--vram", ""]):
            err = StringIO()
            with self.subTest(args=args), redirect_stdout(StringIO()), redirect_stderr(err):
                self.assertEqual(archive_models.main(args), 2)
            self.assertIn(args[0], err.getvalue())

    def test_git_root_from_a_relative_path_below_the_root(self) -> None:
        # pack-agent-composer-2d221dada3: Path(".").parents is empty.
        import os

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / ".git").mkdir()
            (root / "a" / "b").mkdir(parents=True)
            self.addCleanup(os.chdir, os.getcwd())
            os.chdir(root / "a" / "b")
            found = archive_models.git_root(Path("."))
            os.chdir(root)
        self.assertEqual(found, root)

    def test_vram_list_hides_models_that_do_not_fit(self) -> None:
        from io import StringIO
        from contextlib import redirect_stdout

        buf = StringIO()
        with redirect_stdout(buf):
            code = archive_models.main(["--vram", "8"])
        self.assertEqual(code, 0)
        text = buf.getvalue()
        self.assertIn("hexgrad/Kokoro-82M", text)
        self.assertIn("black-forest-labs/flux-3-image-klein", text)
        self.assertNotIn("Wan-AI/Wan2.2-TI2V-5B", text)
        self.assertNotIn("moonshotai/Kimi-K3.1-Pro", text)
        self.assertIn("No vram_gb", text)

    def test_vram_rejects_zero(self) -> None:
        self.assertEqual(archive_models.main(["--vram", "0"]), 2)

    def test_optional_number_rejects_non_finite(self) -> None:
        # pack-agent-composer-c731c6ac36: NaN and inf are not valid non-negative numbers.
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad):
                self.assertIsNone(archive_models._optional_number(bad))

    def test_vram_rejects_non_finite(self) -> None:
        # pack-agent-composer-b73bf05840: --vram must reject nan/inf instead of silently breaking filter.
        for bad in ("nan", "inf", "-inf", "NaN", "Infinity"):
            with self.subTest(vram=bad):
                self.assertEqual(archive_models.main([f"--vram={bad}"]), 2)

    def test_record_serialises_concurrent_index_updates(self) -> None:
        # pack-agent-composer-a04ae0e975: concurrent _record calls must not drop each other's entries.
        import json
        import tempfile
        import threading
        import time
        from unittest import mock

        first, second = archive_models.load_catalog()[:2]
        orig_load = archive_models._load_index

        def slow_load(dest: Path) -> dict:
            data = orig_load(dest)
            time.sleep(0.05)
            return data

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            errors: list[BaseException] = []

            def worker(model: dict) -> None:
                try:
                    archive_models._record(dest, model, "hf", None)
                except BaseException as exc:
                    errors.append(exc)

            with mock.patch.object(archive_models, "_load_index", side_effect=slow_load):
                t1 = threading.Thread(target=worker, args=(first,))
                t2 = threading.Thread(target=worker, args=(second,))
                t1.start()
                t2.start()
                t1.join()
                t2.join()

            self.assertEqual(errors, [])
            index = json.loads((dest / "index.json").read_text(encoding="utf-8"))
            self.assertEqual({row["repo"] for row in index["models"]}, {first["repo"], second["repo"]})

    def test_record_rebuilds_index_when_it_is_not_an_object(self) -> None:
        # pack-agent-composer-9dc865cda7: a JSON list or undecodable index used to crash _record.
        import tempfile

        model = {
            "repo": "org/name",
            "category": "text",
            "tier": "practical",
            "license": "Apache-2.0",
            "why": "test",
        }
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (dest / "index.json").write_text("[]\n", encoding="utf-8")
            archive_models._record(dest, model, "huggingface_hub", "abc123")
            loaded = __import__("json").loads((dest / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["models"][0]["repo"], "org/name")
            (dest / "index.json").write_bytes(b"\xff\xfe not utf-8")
            archive_models._record(dest, model, "huggingface_hub", "abc123")
            loaded = __import__("json").loads((dest / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["models"][0]["revision"], "abc123")

    def test_a_corrupt_index_keeps_the_earlier_entries(self) -> None:
        # pack-agent-composer-56d52dde8b: an unparsable index was overwritten with one entry.
        import json
        from contextlib import redirect_stderr
        from io import StringIO

        dest = self._dest()
        first, second = archive_models.load_catalog()[:2]
        archive_models._record(dest, first, "hf", None)
        (dest / "index.json").write_text('{"models": [', encoding="utf-8")
        err = StringIO()
        with redirect_stderr(err):
            archive_models._record(dest, second, "hf", None)
        index = json.loads((dest / "index.json").read_text(encoding="utf-8"))
        self.assertEqual({row["repo"] for row in index["models"]}, {first["repo"], second["repo"]})
        self.assertEqual((dest / "index.json.corrupt").read_text(encoding="utf-8"), '{"models": [')
        self.assertIn("index.json.corrupt", err.getvalue())

    def test_a_missing_index_keeps_the_earlier_entries(self) -> None:
        # pack-agent-composer-efd8591d14: with index.json gone, the next archive wrote an index of one.
        import json

        dest = self._dest()
        first, second = archive_models.load_catalog()[:2]
        archive_models._record(dest, first, "hf", None)
        (dest / "index.json").unlink()
        archive_models._record(dest, second, "hf", None)
        index = json.loads((dest / "index.json").read_text(encoding="utf-8"))
        self.assertEqual({row["repo"] for row in index["models"]}, {first["repo"], second["repo"]})
        self.assertEqual(archive_models._load_index(self._dest() / "new"), {"models": []})

    def test_a_rebuilt_index_lists_a_recategorised_model_once(self) -> None:
        # #260: the old category's folder keeps its ARCHIVE.json, so the model was listed twice.
        import json

        dest = self._dest()
        model = {**archive_models.load_catalog()[0], "category": "text"}
        for category, archived_at in (("video", "2026-12-02T00:00:00+00:00"), ("text", "2026-12-01T00:00:00+00:00")):
            sidecar = archive_models.model_dir(dest, {**model, "category": category}) / "ARCHIVE.json"
            sidecar.parent.mkdir(parents=True)
            sidecar.write_text(json.dumps({"repo": model["repo"], "category": category, "archived_at": archived_at}),
                               encoding="utf-8")
        rows = archive_models._load_index(dest)["models"]
        self.assertEqual([(row["repo"], row["category"]) for row in rows], [(model["repo"], "video")])

    def test_download_pins_the_revision_that_gets_recorded(self) -> None:
        # pack-agent-composer-a1c4adc2ae: revision was resolved after the download.
        import tempfile
        from unittest import mock

        model = {
            "repo": "org/name",
            "category": "text",
            "tier": "practical",
            "license": "Apache-2.0",
            "why": "test",
        }
        seen: dict = {}

        def fake_download(repo, folder, revision=None):
            seen["revision"] = revision
            folder.mkdir(parents=True, exist_ok=True)
            return "huggingface_hub"

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            with mock.patch.object(archive_models, "downloader", return_value="huggingface_hub"), \
                    mock.patch.object(archive_models, "_revision", return_value="deadbeef"), \
                    mock.patch.object(archive_models, "_download", side_effect=fake_download):
                code = archive_models.archive_models([model], dest, dry_run=False)
            self.assertEqual(code, 0)
            self.assertEqual(seen["revision"], "deadbeef")
            recorded = __import__("json").loads(
                (archive_models.model_dir(dest, model) / "ARCHIVE.json").read_text(encoding="utf-8")
            )
            self.assertEqual(recorded["revision"], "deadbeef")

    def test_dotenv_does_not_override_or_return_the_secret(self) -> None:
        import os
        import tempfile

        previous = os.environ.get("HF_TOKEN")
        previous_dest = os.environ.get("MODEL_ARCHIVE_DIR")
        os.environ["HF_TOKEN"] = "already-set"
        os.environ.pop("MODEL_ARCHIVE_DIR", None)  # set in the caller's shell, it would win over the file
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / ".env"
                path.write_text('HF_TOKEN="from-file"\nMODEL_ARCHIVE_DIR=/from/file\n', encoding="utf-8")
                applied = archive_models.load_dotenv(path)
            self.assertEqual(applied, ["MODEL_ARCHIVE_DIR"])
            self.assertEqual(os.environ["HF_TOKEN"], "already-set")
            self.assertEqual(os.environ["MODEL_ARCHIVE_DIR"], "/from/file")
        finally:
            if previous is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = previous
            if previous_dest is None:
                os.environ.pop("MODEL_ARCHIVE_DIR", None)
            else:
                os.environ["MODEL_ARCHIVE_DIR"] = previous_dest

    def test_dotenv_strips_inline_comments_on_unquoted_values(self) -> None:
        # pack-agent-composer-facf1229a0: KEY=secret # rotated kept the comment in the value.
        import os
        import tempfile

        previous = {key: os.environ.get(key) for key in ("HF_TOKEN", "MODEL_ARCHIVE_DIR")}
        os.environ.pop("HF_TOKEN", None)
        os.environ.pop("MODEL_ARCHIVE_DIR", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / ".env"
                path.write_text(
                    'HF_TOKEN=secret # rotated 2024\nMODEL_ARCHIVE_DIR="/data/archive # keep"\n',
                    encoding="utf-8",
                )
                applied = archive_models.load_dotenv(path)
            self.assertEqual(applied, ["HF_TOKEN", "MODEL_ARCHIVE_DIR"])
            self.assertEqual(os.environ["HF_TOKEN"], "secret")
            self.assertEqual(os.environ["MODEL_ARCHIVE_DIR"], "/data/archive # keep")
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_dotenv_strips_inline_comment_after_quoted_value(self) -> None:
        import os
        import tempfile

        previous = {key: os.environ.get(key) for key in ("HF_TOKEN", "MODEL_ARCHIVE_DIR")}
        os.environ.pop("HF_TOKEN", None)
        os.environ.pop("MODEL_ARCHIVE_DIR", None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / ".env"
                path.write_text(
                    'HF_TOKEN="secret" # rotated 2024\n'
                    "MODEL_ARCHIVE_DIR='/data/archive # keep' # note\n",
                    encoding="utf-8",
                )
                applied = archive_models.load_dotenv(path)
            self.assertEqual(applied, ["HF_TOKEN", "MODEL_ARCHIVE_DIR"])
            self.assertEqual(os.environ["HF_TOKEN"], "secret")
            self.assertEqual(os.environ["MODEL_ARCHIVE_DIR"], "/data/archive # keep")
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_load_index_preserves_prior_corrupt_backup_on_repeat_corruption(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            index_path = dest / "index.json"
            index_path.write_text("first-corrupt\n", encoding="utf-8")
            archive_models._load_index(dest)
            index_path.write_text("second-corrupt\n", encoding="utf-8")
            archive_models._load_index(dest)
            self.assertEqual((dest / "index.json.corrupt").read_text(encoding="utf-8"), "first-corrupt\n")
            self.assertEqual((dest / "index.json.corrupt.1").read_text(encoding="utf-8"), "second-corrupt\n")

    def test_a_corrupt_index_is_backed_up_where_hard_links_are_unsupported(self) -> None:
        # pack-agent-composer-02d66c146e: os.link's EPERM aborted the run and left the bad index in place.
        import errno
        from unittest import mock

        def no_links(src, dst):
            raise OSError(errno.EPERM, "Operation not permitted")

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(archive_models.os, "link", no_links):
            dest = Path(tmp)
            sidecar = dest / "llm" / "org" / "model" / "ARCHIVE.json"
            sidecar.parent.mkdir(parents=True)
            sidecar.write_text('{"repo": "org/model"}', encoding="utf-8")
            for text in ("first-corrupt", "second-corrupt"):
                (dest / "index.json").write_text(text, encoding="utf-8")
                self.assertEqual(archive_models._load_index(dest), {"models": [{"repo": "org/model"}]})
            self.assertFalse((dest / "index.json").exists())
            self.assertEqual((dest / "index.json.corrupt").read_text(encoding="utf-8"), "first-corrupt")
            self.assertEqual((dest / "index.json.corrupt.1").read_text(encoding="utf-8"), "second-corrupt")

    def test_the_dotenv_test_passes_with_model_archive_dir_already_set(self) -> None:
        # pack-agent-composer-678aed5d47
        import os
        from unittest import mock

        inner = GuardTests("test_dotenv_does_not_override_or_return_the_secret")
        result = unittest.TestResult()
        with mock.patch.dict(os.environ, {"MODEL_ARCHIVE_DIR": "/already/set"}):
            inner.run(result)
            self.assertEqual(os.environ["MODEL_ARCHIVE_DIR"], "/already/set")
        self.assertTrue(result.wasSuccessful(), result.failures or result.errors)

    def test_a_cli_download_that_hangs_is_ended(self) -> None:
        # pack-agent-composer-66663063be: the CLI was waited on with no timeout.
        import subprocess
        import tempfile
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from unittest import mock

        def hangs(cmd, timeout=None, **kwargs):
            if timeout is None:
                self.fail("waited on with no timeout")
            raise subprocess.TimeoutExpired(cmd, timeout)

        model = archive_models.load_catalog()[0]
        err = StringIO()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(archive_models, "downloader", lambda: "hf"), \
                mock.patch.object(archive_models.subprocess, "run", hangs), \
                redirect_stdout(StringIO()), redirect_stderr(err):
            code = archive_models.archive_models([model], Path(tmp), dry_run=False)
            self.assertFalse((Path(tmp) / "index.json").exists())
        self.assertEqual(code, 1)
        self.assertIn("timed out", err.getvalue())

    def test_a_library_download_that_hangs_is_ended(self) -> None:
        # pack-agent-composer-8b15600821: snapshot_download ran in process with no deadline.
        # A stand-in huggingface_hub that never returns, found through PYTHONPATH like the real one.
        import os
        import sys
        import tempfile
        import threading
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from unittest import mock

        model = archive_models.load_catalog()[0]
        err = StringIO()
        codes: list[int] = []
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "lib"
            lib.mkdir()
            (lib / "huggingface_hub.py").write_text(
                "import threading\ndef snapshot_download(**kwargs):\n    threading.Event().wait(20)\n", encoding="utf-8"
            )
            dest = Path(tmp) / "dest"

            def run() -> None:
                codes.append(archive_models.archive_models([model], dest, dry_run=False))

            with mock.patch.object(archive_models, "downloader", lambda: "huggingface_hub"), \
                    mock.patch.object(archive_models, "_revision", lambda repo: None), \
                    mock.patch.object(archive_models, "DOWNLOAD_TIMEOUT_S", 1), \
                    mock.patch.dict(os.environ, {"PYTHONPATH": str(lib)}), \
                    mock.patch.object(sys, "path", [str(lib), *sys.path]), \
                    redirect_stdout(StringIO()), redirect_stderr(err):
                worker = threading.Thread(target=run, daemon=True)
                worker.start()
                worker.join(10)
                hung = worker.is_alive()
                if hung:
                    worker.join()
            sys.modules.pop("huggingface_hub", None)
        self.assertFalse(hung, "the download outlived its deadline")
        self.assertEqual(codes, [1])
        self.assertIn("timed out", err.getvalue())

    def test_a_library_download_passes_repo_folder_and_revision(self) -> None:
        import json
        import os
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "huggingface_hub.py").write_text(
                "import json, os\ndef snapshot_download(**kwargs):\n"
                "    open(os.path.join(kwargs['local_dir'], 'seen.json'), 'w').write(json.dumps(kwargs))\n",
                encoding="utf-8",
            )
            with mock.patch.object(archive_models, "downloader", lambda: "huggingface_hub"), \
                    mock.patch.dict(os.environ, {"PYTHONPATH": tmp}):
                for revision in ("deadbeef", None):
                    folder = Path(tmp) / f"out-{revision}"
                    self.assertEqual(archive_models._download("org/name", folder, revision), "huggingface_hub")
                    seen = json.loads((folder / "seen.json").read_text(encoding="utf-8"))
                    self.assertEqual(seen, {"repo_id": "org/name", "local_dir": str(folder), "revision": revision})

    def test_a_library_download_ignores_modules_in_the_current_directory(self) -> None:
        # The user may run this from a downloaded model's folder: a huggingface_hub.py there must not run.
        import os
        import tempfile
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            marker = "def snapshot_download(**kwargs):\n    open({!r}, 'w').close()\n"
            for name in ("lib", "cwd"):
                (Path(tmp) / name).mkdir()
                (Path(tmp) / name / "huggingface_hub.py").write_text(
                    marker.format(str(Path(tmp) / f"ran-{name}")), encoding="utf-8"
                )
            self.addCleanup(os.chdir, os.getcwd())
            os.chdir(Path(tmp) / "cwd")
            with mock.patch.object(archive_models, "downloader", lambda: "huggingface_hub"), \
                    mock.patch.dict(os.environ, {"PYTHONPATH": str(Path(tmp) / "lib")}):
                archive_models._download("org/name", Path(tmp) / "out")
            self.assertEqual(sorted(p.name for p in Path(tmp).glob("ran-*")), ["ran-lib"])


if __name__ == "__main__":
    unittest.main()
