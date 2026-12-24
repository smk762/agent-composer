"""The workflows pin what they run. Stdlib only:

    python3 -m unittest discover -s scripts/tests

Actions are referenced by full commit SHA (a tag can be moved to other code), and ruff by
exact version (the lint gates depend on specific rule codes and their behaviour).
"""

import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CI = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.y*ml"))


class CiPinTests(unittest.TestCase):
    def test_actions_are_pinned_to_commit_shas(self) -> None:
        for workflow in WORKFLOWS:
            uses = re.findall(r"^\s*-?\s*uses:\s*(\S+)", workflow.read_text(encoding="utf-8"), re.M)
            self.assertTrue(uses, f"no `uses:` steps found in {workflow.name}")
            for ref in uses:
                with self.subTest(workflow=workflow.name, ref=ref):
                    self.assertRegex(ref, r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")

    def test_ruff_is_pinned_to_an_exact_version(self) -> None:
        installs = [line for line in CI.splitlines() if "pip install" in line and "ruff" in line]
        self.assertTrue(installs, "ruff is not installed in ci.yml")
        for line in installs:
            with self.subTest(line=line):
                self.assertRegex(line, r"ruff==\d+\.\d+\.\d+")


class SuiteRulesTests(unittest.TestCase):
    def test_the_suite_rules_run_pinned_with_a_baseline(self) -> None:
        # The ruff job leaves S110/S112 to the suite rules' silent-except, so dropping this job loses them.
        self.assertRegex(CI, r"(?m)^  suite-rules:\n(?:    #.*\n)*    uses: smk762/argus-ci/\.github/workflows/"
                             r"suite-rules\.yml@[0-9a-f]{40}\b")
        self.assertTrue((ROOT / ".suite-rules-baseline.json").is_file(), "no .suite-rules-baseline.json")

    def test_the_baseline_holds_no_admin_or_agent_file_hits(self) -> None:
        # pack-agent-composer-7d1920d415, pack-agent-composer-c1bc5e0c45: the admin checks fail closed and
        # .github/CODEOWNERS owns the agent files, so an entry here could only hide a regression.
        entries = json.loads((ROOT / ".suite-rules-baseline.json").read_text(encoding="utf-8"))["entries"]
        kept = [e for e in entries if e["rule"] in ("admin-fail-open", "agent-instruction-owners")]
        self.assertEqual(kept, [])
        self.assertNotIn("ARGUS_ADMIN_OPEN", (ROOT / "docker-compose.yml").read_text(encoding="utf-8"))


class CiPermissionsTests(unittest.TestCase):
    def test_workflow_token_is_read_only(self) -> None:
        # A top-level block caps every job's GITHUB_TOKEN; without one it gets the repo default.
        self.assertRegex(CI, r"(?m)^permissions:\n  contents: read\n")
        self.assertNotRegex(CI, r"(?m)^\s+\w[\w-]*: write\b")


if __name__ == "__main__":
    unittest.main()
