#!/usr/bin/env python3
"""Print a version's section of CHANGELOG.md, the text of its GitHub Release.

    python3 scripts/release_notes.py v0.2.0 > notes.md

Exits 1 when the version has no section or an empty one, or isn't X.Y.Z or X.Y.Z-rcN, so a bad tag, or one cut before
the changelog was updated, fails before anything is published. Standard library only.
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


def unwrap(markdown: str) -> str:
    """Join wrapped lines: a GitHub Release shows every line break inside a paragraph or list item."""
    lines: list[str] = []
    fenced = False
    for line in markdown.splitlines():
        fence = line.lstrip().startswith("```")
        starts_block = fence or not line.strip() or re.match(r"\s*([-*+]|\d+\.|#+|>|\|)(\s|$)", line)
        after_text = lines and lines[-1].strip() and not re.match(r"#+\s|\s*(```|\|)", lines[-1])
        if fenced or starts_block or not after_text:
            lines.append(line)
        else:
            lines[-1] += " " + line.strip()
        fenced ^= fence
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: release_notes.py <tag or version>", file=sys.stderr)
        return 2
    version = argv[0].removeprefix("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+(-rc\d+)?", version):
        # The image tags are strict semver: v0.2.0rc1 would publish nothing under its own name.
        print(f"{argv[0]} is not vX.Y.Z or vX.Y.Z-rcN", file=sys.stderr)
        return 1
    notes = section(CHANGELOG.read_text(encoding="utf-8"), version)
    if not notes:
        print(f"CHANGELOG.md has no section for {version}", file=sys.stderr)
        return 1
    print(unwrap(notes))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
