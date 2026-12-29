"""scripts/check_branch_rules.py: the "main never ahead of dev" rule, on throwaway git repos. Stdlib and git only."""

import contextlib
import importlib.util
import io
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("check_branch_rules", REPO / "scripts" / "check_branch_rules.py")
rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rules)

GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


class _Base(unittest.TestCase):
    def _rules(self, *argv: str) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            return rules.main(list(argv)), err.getvalue()


class PrBaseTests(_Base):
    def test_a_pr_into_main_must_come_from_dev(self) -> None:
        for base, head, allowed in (
            ("main", "dev", True),  # the release PR
            ("dev", "feat/x", True),
            ("main", "feat/x", False),
            ("main", "someone/agent-composer:dev", False),  # a fork's dev
        ):
            with self.subTest(base=base, head=head):
                self.assertEqual(self._rules("pr-base", "--base", base, "--head", head)[0], 0 if allowed else 1)


class MainTreeTests(_Base):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self._git("init", "-q", "-b", "start")
        self._commit("a.txt")
        self._git("branch", "main")

    def _git(self, *args: str) -> None:
        subprocess.run(["git", "-C", str(self.repo), *args], check=True, capture_output=True, timeout=60,
                       env={**os.environ, **GIT_ENV})

    def _commit(self, name: str, branch: str = "dev") -> None:
        self._git("checkout", "-q", *(["-b"] if not any(self.repo.glob("*.txt")) else []), branch)
        (self.repo / name).write_text(name, encoding="utf-8")
        self._git("add", name)
        self._git("commit", "-q", "-m", name)

    def _release(self) -> None:
        self._git("checkout", "-q", "main")
        self._git("merge", "-q", "--no-ff", "-m", "release", "dev")

    def _main_tree(self, main: str = "main") -> tuple[int, str]:
        return self._rules("main-tree", "--repo", str(self.repo), "--dev", "dev", "--main", main)

    def test_main_behind_or_level_with_dev_passes(self) -> None:
        self._commit("b.txt")
        self.assertEqual(self._main_tree()[0], 0)
        self._git("branch", "-f", "main", "dev")  # a fast-forward release
        self.assertEqual(self._main_tree()[0], 0)

    def test_a_release_merge_commit_passes_and_still_does_once_dev_moves_on(self) -> None:
        for name in ("b.txt", "c.txt"):
            self._commit(name)
            self.assertEqual(self._main_tree()[0], 0)
            self._release()
            self.assertEqual(self._main_tree()[0], 0)

    def test_work_only_on_main_fails_even_behind_a_release_merge(self) -> None:
        self._commit("hotfix.txt", branch="main")
        code, err = self._main_tree()
        self.assertEqual(code, 1)
        self.assertIn("hotfix.txt", err)
        self._commit("b.txt")
        self._release()
        self.assertEqual(self._main_tree()[0], 1)

    def test_a_commit_on_main_and_its_revert_fail(self) -> None:
        # #259: the trees match again, so comparing them alone passed it.
        self._commit("b.txt")
        self._release()
        self._commit("hotfix.txt", branch="main")
        self._git("revert", "--no-edit", "HEAD")
        code, err = self._main_tree()
        self.assertEqual(code, 1)
        self.assertIn("hotfix.txt", err)
        self.assertNotIn("release", err.splitlines()[1])

    def test_a_ref_that_does_not_resolve_is_an_error_not_a_pass(self) -> None:
        for ref in ("nope", "--output=x"):
            with self.subTest(ref=ref):
                self.assertEqual(self._rules("main-tree", "--repo", str(self.repo), "--dev", "dev", f"--main={ref}")[0], 2)


class WorkflowTests(unittest.TestCase):
    def test_the_workflow_runs_both_checks_read_only(self) -> None:
        text = (REPO / ".github" / "workflows" / "branch-rules.yml").read_text(encoding="utf-8")
        for command in ("check_branch_rules.py pr-base", "check_branch_rules.py main-tree"):
            self.assertIn(command, text)
        self.assertRegex(text, r"(?m)^permissions:\n  contents: read\n")
        self.assertNotIn("write", text)

    def test_main_tree_runs_on_pushes_only(self) -> None:
        # #259: on PRs, one commit on main turned every PR red, the one fixing it included.
        text = (REPO / ".github" / "workflows" / "branch-rules.yml").read_text(encoding="utf-8")
        job = text[text.index("\n  main-tree:\n"):]
        self.assertRegex(job, r"(?m)^    if: github\.event_name == 'push'$")

    def test_the_checker_needs_owner_review(self) -> None:
        owners = (REPO / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
        self.assertRegex(owners, r"(?m)^/scripts/check_branch_rules\.py @")

    def test_the_workflow_checks_out_the_trusted_branch_for_the_checker(self) -> None:
        # pack-agent-composer-7a2ffac5d7: checking out the PR head lets a PR edit scripts/check_branch_rules.py to pass.
        text = (REPO / ".github" / "workflows" / "branch-rules.yml").read_text(encoding="utf-8")
        checkouts = re.findall(r"(?m)^[ \t]*- uses: actions/checkout@\S+.*(?:\n[ \t]+(?![ \t]*- ).*)*", text)
        self.assertEqual(len(checkouts), 2)
        for block in checkouts:
            self.assertRegex(block, r"ref:\s*\$\{\{\s*github\.event\.repository\.default_branch\s*\}\}", block)


if __name__ == "__main__":
    unittest.main()
