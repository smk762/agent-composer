"""Pinned packages that only add advisories: a pin nothing imports is dropped, not bumped."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class UnusedPinTests(unittest.TestCase):
    def test_pillow_is_pinned_only_if_the_app_imports_it(self) -> None:
        # pack-agent-composer-4fe4915bf2: pillow was pinned, flagged by a string of advisories, and unused.
        pinned = re.search(r"^pillow\b", (ROOT / "requirements.txt").read_text(encoding="utf-8"), re.M | re.I)
        imported = [p.name for p in (ROOT / "app").rglob("*.py")
                    if re.search(r"^\s*(?:from|import) PIL\b", p.read_text(encoding="utf-8"), re.M)]
        self.assertEqual(bool(pinned), bool(imported), f"pinned: {bool(pinned)}, imported by: {imported}")


if __name__ == "__main__":
    unittest.main()
