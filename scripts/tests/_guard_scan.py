"""Shared file walking for the stdlib class-guard tests (not a test module itself)."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "fixtures", "tests", "build", "dist", ".claude"}
# The services' shipped code: what the images run.
SERVICE_DIRS = ("rag-chat/app", "rag-ingest/app", "modernbert/app", "infinity-manager")
MIN_REASON = 10


def python_files(*roots: str):
    """Every .py under *roots* (repo-relative; all of the repo when empty), skipping tests and fixtures."""
    bases = [REPO / r for r in roots] if roots else [REPO]
    for base in bases:
        for path in sorted(base.rglob("*.py")):
            if not SKIP_DIRS & set(path.relative_to(REPO).parts):
                yield path


def compose_files():
    return sorted(REPO.glob("docker-compose*.yml"))


def reasoned_noqa(line: str, code: str) -> bool:
    """``# noqa: <code> <reason>`` with a reason of at least MIN_REASON characters."""
    m = re.search(rf"#\s*noqa:\s*{code}\b\s*(.*)$", line)
    return bool(m) and len(m.group(1).strip()) >= MIN_REASON
