"""Agent coding-pack rule files stay aligned and non-contradictory on env/settings files. Stdlib only."""

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CURSOR_RULE = REPO / ".cursor" / "rules" / "agent-coding-packs.mdc"
AGENTS_MD = REPO / "AGENTS.md"

_BLOCK_RE = re.compile(
    r"<!-- ai-audit:agent-packs:start -->\s*\n"
    r"#+\s+[^\n]+\n+"
    r"(.*?)\n"
    r"<!-- ai-audit:agent-packs:end -->",
    re.DOTALL,
)
_UNQUALIFIED_BAN_RE = re.compile(
    r"\b(?:don't|do\s+not|never)\s+open\s+(?!any\s+other\b|other\b)(?:`.env`\s+or\s+)?settings\s+or\s+\.?env\s+files?\b",
    re.IGNORECASE,
)


def _pack_stub_body(text: str) -> str:
    match = _BLOCK_RE.search(text)
    if match is None:
        raise AssertionError("missing ai-audit:agent-packs marker block")
    return match.group(1).strip()


def _has_env_file_contradiction(text: str) -> bool:
    """True when instructions tell agents to read suite.env while also issuing an unqualified ban on settings/env files."""
    mentions_suite_env = "suite.env" in text
    has_unqualified_ban = bool(_UNQUALIFIED_BAN_RE.search(text))
    return mentions_suite_env and has_unqualified_ban


class AgentPackRulesTests(unittest.TestCase):
    def test_cursor_rule_and_agents_md_share_the_same_pack_stub(self) -> None:
        cursor_body = _pack_stub_body(CURSOR_RULE.read_text(encoding="utf-8"))
        agents_body = _pack_stub_body(AGENTS_MD.read_text(encoding="utf-8"))
        self.assertEqual(cursor_body, agents_body)
        self.assertIn("~/.config/argus/suite.env", cursor_body)
        self.assertIn("/etc/argus/suite.env", cursor_body)
        self.assertIn("not this repo's `.env`", cursor_body)

    def test_pack_instructions_do_not_contradict_themselves_on_env_files(self) -> None:
        # pack-agent-composer-71523f7c4e: naming suite.env as the source while issuing a blanket
        # "don't open settings or env files" ban left secrets-handling rules contradictory.
        for path in (CURSOR_RULE, AGENTS_MD):
            with self.subTest(path=path.relative_to(REPO).as_posix()):
                text = path.read_text(encoding="utf-8")
                self.assertFalse(_has_env_file_contradiction(text))

    def test_contradiction_detector_flags_blanket_ban_paired_with_suite_env(self) -> None:
        contradictory = (
            "Read ~/.config/argus/suite.env or /etc/argus/suite.env with sed.\n"
            "In neither place? Ask the user; don't open settings or env files to find it.\n"
        )
        consistent_qualified = (
            "Read ~/.config/argus/suite.env or /etc/argus/suite.env with sed.\n"
            "In neither place? Ask the user; don't open any other settings or env file to find it.\n"
        )
        self.assertTrue(_has_env_file_contradiction(contradictory))
        self.assertFalse(_has_env_file_contradiction(consistent_qualified))


if __name__ == "__main__":
    unittest.main()
