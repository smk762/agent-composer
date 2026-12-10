"""scripts/archive_models.py: catalog selection and the no-download guards."""

import importlib.util
import sys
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


class GuardTests(unittest.TestCase):
    def test_list_does_not_need_a_dest(self) -> None:
        self.assertEqual(archive_models.main([]), 0)

    def test_flagship_download_needs_allow_large(self) -> None:
        code = archive_models.main(
            ["--download", "--tier", "flagship", "--dest", "/tmp/model-archive-test"]
        )
        self.assertEqual(code, 2)

    def test_dry_run_of_a_flagship_does_not_fetch(self) -> None:
        from io import StringIO
        from contextlib import redirect_stdout

        buf = StringIO()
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
                    "/tmp/model-archive-test",
                ]
            )
        self.assertEqual(code, 0)
        self.assertIn("moonshotai/Kimi-K3.1-Pro", buf.getvalue())
        self.assertFalse(Path("/tmp/model-archive-test/index.json").exists())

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
        dest = Path("/tmp/model-archive-test")
        with redirect_stdout(buf):
            code = archive_models.main(
                ["--download", "--dry-run", "--tier", "practical", "--dest", str(dest)]
            )
        self.assertEqual(code, 0)
        text = buf.getvalue()
        self.assertIn("Qwen/Qwen3-ASR-1.7B", text)
        self.assertNotIn("moonshotai/Kimi-K3.1-Pro", text)
        self.assertFalse((dest / "index.json").exists())


if __name__ == "__main__":
    unittest.main()
