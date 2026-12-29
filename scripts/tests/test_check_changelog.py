"""scripts/check_changelog.py: operator-facing changes need a CHANGELOG.md line. Stdlib and git only."""

import contextlib
import importlib.util
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("check_changelog", REPO / "scripts" / "check_changelog.py")
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


class MissingEntryTests(unittest.TestCase):
    def test_operator_facing_files_need_an_entry(self) -> None:
        for path in ("docker-compose.yml", "docker-compose.lan-ollama.yml", ".env.example",
                     "rag-chat/app/routers/voice.py", "rag-ingest/app/main.py"):
            with self.subTest(path=path):
                self.assertTrue((REPO / path).is_file(), path)
                self.assertEqual(check.missing_entry([path, "README.md"]), [path])
                self.assertEqual(check.missing_entry([path, "CHANGELOG.md"]), [])

    def test_other_files_do_not(self) -> None:
        self.assertEqual(check.missing_entry(["rag-chat/tests/test_voice_fixes.py", "docs/api.md", "scripts/x.py"]), [])


class MainTests(unittest.TestCase):
    def test_only_the_prs_own_changes_count(self) -> None:
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
        with tempfile.TemporaryDirectory() as tmp:
            def git(*args: str) -> None:
                subprocess.run(["git", *args], cwd=tmp, env=env, check=True, capture_output=True, timeout=60)

            def commit(name: str) -> None:
                Path(tmp, name).write_text(name, encoding="utf-8")
                git("add", name)
                git("commit", "-q", "-m", name)

            def run(base: str) -> int:
                with contextlib.chdir(tmp), contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    return check.main(["--base", base])

            git("init", "-q", "-b", "dev")
            commit("a.txt")
            git("checkout", "-q", "-b", "pr")
            commit("b.txt")
            git("checkout", "-q", "dev")
            commit("docker-compose.yml")  # dev moved on; not the PR's change
            git("checkout", "-q", "pr")
            self.assertEqual(run("dev"), 0)
            commit(".env.example")
            self.assertEqual(run("dev"), 1)
            commit("CHANGELOG.md")
            self.assertEqual(run("dev"), 0)
            self.assertEqual(run("nope"), 2)


if __name__ == "__main__":
    unittest.main()
