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
# A setext heading underline (=== or ---) or a thematic break: a line of its own, never joined to its neighbours.
RULE = re.compile(r"[ ]{0,3}(=+|-+|\*{3,}|_{3,})\s*$")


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
    fence_char = ""
    fence_len = 0
    for line in markdown.splitlines():
        fence_match = re.match(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$", line)
        if fence_char:
            lines.append(line)
            if (
                fence_match
                and fence_match.group(1)[0] == fence_char
                and len(fence_match.group(1)) >= fence_len
                and not fence_match.group(2).strip()
            ):
                fence_char = ""
                fence_len = 0
            continue
        if fence_match and not (fence_match.group(1)[0] == "`" and "`" in fence_match.group(2)):
            fence_char = fence_match.group(1)[0]
            fence_len = len(fence_match.group(1))
            lines.append(line)
            continue
        starts_block = (
            not line.strip() or RULE.match(line) or re.match(r"\s*([-*+]|\d+\.|#+|>|\|)(\s|$)", line)
        )
        prev = lines[-1] if lines else ""
        # Preserve explicit CommonMark hard line breaks (two+ trailing spaces or an unescaped trailing \).
        hard_break = prev.endswith("  ") or (
            prev.endswith("\\") and (len(prev) - len(prev.rstrip("\\"))) % 2 == 1
        )
        prev_was_fence = bool(re.match(r"^[ ]{0,3}(`{3,}|~{3,})\s*$", prev))
        after_text = (
            bool(prev.strip())
            and not prev_was_fence
            and not RULE.match(prev)
            and not re.match(r"#+\s|\s*\|", prev)
            and not hard_break
        )
        if starts_block or not after_text:
            lines.append(line)
        else:
            lines[-1] += " " + line.strip()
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
