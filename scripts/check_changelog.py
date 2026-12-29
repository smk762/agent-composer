#!/usr/bin/env python3
"""A PR that touches what operators see adds a CHANGELOG.md line (CLAUDE.md "Changelog and releases").

    check_changelog.py --base <ref> [--head <ref>]

Run by .github/workflows/changelog.yml; the PR label ``no-changelog`` skips it there. Only the paths below count, so
it is a reminder, not proof: a change elsewhere can need a line too. Exit 0 when the rule holds, 1 when a line is
missing, 2 on a git error.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

CHANGELOG = "CHANGELOG.md"
# Settings, ports and services; and the files that define the services' routes.
OPERATOR_FACING = re.compile(
    r"docker-compose[^/]*\.yml|\.env\.example|rag-chat/app/routers/.+\.py|rag-ingest/app/main\.py"
    r"|modernbert/app/main\.py|infinity-manager/manager\.py"
)


def missing_entry(changed: list[str]) -> list[str]:
    """The operator-facing files among *changed*, when CHANGELOG.md isn't one of them."""
    return [] if CHANGELOG in changed else [path for path in changed if OPERATOR_FACING.fullmatch(path)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", default="HEAD")
    args = parser.parse_args(argv)
    # Three dots: the PR's own changes, not what the base gained since.
    diff = subprocess.run(["git", "diff", "--name-only", "--no-renames", "--end-of-options", f"{args.base}...{args.head}", "--"],
                          capture_output=True, encoding="utf-8", errors="replace", check=False, timeout=60)
    if diff.returncode != 0:
        print(f"error: {diff.stderr.strip()}", file=sys.stderr)
        return 2
    files = missing_entry(diff.stdout.splitlines())
    if files:
        print("These files change what someone running the stack sees, but CHANGELOG.md has no new line:\n  "
              + "\n  ".join(files)
              + "\nAdd one under [Unreleased], or label the PR no-changelog if nobody would notice.", file=sys.stderr)
        return 1
    print("changelog: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
