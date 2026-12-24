#!/usr/bin/env python3
"""Print a version's section of CHANGELOG.md, the text of its GitHub Release.

    python3 scripts/release_notes.py v0.2.0 > notes.md

Exits 1 when the version has no section or an empty one, so a tag cut before the changelog was updated fails before
anything is published. Standard library only.
"""

import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parents[1] / "CHANGELOG.md"


def section(changelog: str, version: str) -> str:
    """The body under ``## [version]``, up to the next version or the link list at the end ("" when absent)."""
    found: list[str] | None = None
    for line in changelog.splitlines():
        if line.startswith("## ["):
            if found is not None:
                break
            if line.startswith(f"## [{version}]"):
                found = []
        elif found is not None:
            if re.match(r"\[[^\]]+\]: \S+$", line):
                break
            found.append(line)
    return "\n".join(found or []).strip()


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: release_notes.py <tag or version>", file=sys.stderr)
        return 2
    version = argv[0].removeprefix("v")
    notes = section(CHANGELOG.read_text(encoding="utf-8"), version)
    if not notes:
        print(f"CHANGELOG.md has no section for {version}", file=sys.stderr)
        return 1
    print(notes)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
