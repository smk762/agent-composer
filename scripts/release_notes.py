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
FENCE = re.compile(r"(`{3,}|~{3,})(.*)$")
ITEM = re.compile(r" *([-*+]|\d+[.)])( {1,4}(?=\S)| )")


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
    """Join wrapped lines: a GitHub Release shows every line break inside a paragraph or list item. Code, fenced or
    indented, keeps its lines, inside a list item too."""
    lines: list[str] = []
    items: list[int] = []  # the column where the text of each open list item starts, outermost first
    fence = ""  # the open fence
    last = "blank"  # what the line before was: blank, code, block (a heading, rule, table row or fence) or text
    for raw in markdown.splitlines():
        line = raw.expandtabs(4)  # a tab indents to the next multiple of four; the output keeps the line as written
        indent = len(line) - len(line.lstrip(" "))
        base = items[-1] if items else 0
        if fence:
            lines.append(raw)
            closing = FENCE.match(line.strip())
            if closing and closing[1].startswith(fence) and not closing[2] and indent < base + 4:
                fence, last = "", "block"
            continue
        if not line.strip():
            lines.append(raw)
            last = "blank"
            continue
        item = ITEM.match(line)
        starts_block = bool(RULE.match(line) or re.match(r"\s*(([-*+]|\d+[.)]|#+|>)(\s|$)|\|)", line))
        if last != "text" or starts_block or FENCE.match(line.lstrip(" ")):
            while items and indent < items[-1]:
                items.pop()
            base = items[-1] if items else 0
        # Four spaces past the text around it is code, except right after a paragraph, which it continues.
        if last != "text" and indent >= base + 4:
            lines.append(raw)
            last = "code"
            continue
        if item and not RULE.match(line):
            items.append(len(item[0]))
        opening = FENCE.match(line[len(item[0]):] if item else line.lstrip(" "))
        if opening and indent < base + 4 and not (opening[1][0] == "`" and "`" in opening[2]):
            fence = opening[1]
            lines.append(raw)
            continue
        prev = lines[-1] if lines else ""
        # Preserve explicit CommonMark hard line breaks (two+ trailing spaces or an unescaped trailing \).
        hard_break = prev.endswith("  ") or (
            prev.endswith("\\") and (len(prev) - len(prev.rstrip("\\"))) % 2 == 1
        )
        if starts_block or last != "text" or hard_break:
            lines.append(raw)
        else:
            lines[-1] += " " + line.strip()
        last = "block" if RULE.match(line) or re.match(r"\s*(#+(\s|$)|\|)", line) else "text"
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
