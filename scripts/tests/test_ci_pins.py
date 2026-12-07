"""The CI workflow pins what it runs. Stdlib only:

    python3 -m unittest discover -s scripts/tests

Actions are referenced by full commit SHA (a tag can be moved to other code), and ruff by
exact version (the lint gates depend on specific rule codes and their behaviour).
"""

import re
import unittest
from pathlib import Path

CI = (Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml").read_text()


class CiPinTests(unittest.TestCase):
    def test_actions_are_pinned_to_commit_shas(self) -> None:
        uses = re.findall(r"^\s*-?\s*uses:\s*(\S+)", CI, re.M)
        self.assertTrue(uses, "no `uses:` steps found in ci.yml")
        for ref in uses:
            with self.subTest(ref=ref):
                self.assertRegex(ref, r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")

    def test_ruff_is_pinned_to_an_exact_version(self) -> None:
        installs = [line for line in CI.splitlines() if "pip install" in line and "ruff" in line]
        self.assertTrue(installs, "ruff is not installed in ci.yml")
        for line in installs:
            with self.subTest(line=line):
                self.assertRegex(line, r"ruff==\d+\.\d+\.\d+")


class CiPermissionsTests(unittest.TestCase):
    def test_workflow_token_is_read_only(self) -> None:
        # A top-level block caps every job's GITHUB_TOKEN; without one it gets the repo default.
        self.assertRegex(CI, r"(?m)^permissions:\n  contents: read\n")
        self.assertNotRegex(CI, r"(?m)^\s+\w[\w-]*: write\b")


if __name__ == "__main__":
    unittest.main()
