"""Debug-print class guard (ai-code-auditor pack-class-debug-print). Stdlib only:

    python3 -m unittest discover -s scripts/tests

CI runs ruff ``T201`` over the services' code (``rag-chat/app``, ``rag-ingest/app``,
``modernbert/app``, ``infinity-manager``). A ``print()`` there writes to the container's stdout,
around the logger: use ``logging``. A command-line entry point that must print marks the line
``# noqa: T201 <reason>``; this test is the same rule, plus a check that the reason is given.
Scripts under ``scripts/`` are CLIs and are out of scope.

It fires on ``fixtures/debug_print_guard/unguarded.py``, stays quiet on ``guarded.py``, and
finds nothing unmarked in the services.
"""

import ast
import unittest
from pathlib import Path

from _guard_scan import FIXTURES, REPO, SERVICE_DIRS, python_files, reasoned_noqa


def violations(source: str, name: str = "<src>") -> list[str]:
    lines = source.splitlines()
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
            if not reasoned_noqa(lines[node.lineno - 1], "T201"):
                out.append(f"{name}:{node.lineno}: print() (use logging, or '# noqa: T201 <reason>')")
    return out


class DebugPrintGuardTests(unittest.TestCase):
    def test_fires_on_the_unguarded_fixture(self) -> None:
        self.assertEqual(len(violations((FIXTURES / "debug_print_guard" / "unguarded.py").read_text())), 1)

    def test_silent_on_the_guarded_fixture(self) -> None:
        self.assertEqual(violations((FIXTURES / "debug_print_guard" / "guarded.py").read_text()), [])

    def test_a_noqa_needs_a_reason(self) -> None:
        self.assertEqual(len(violations('print("x")  # noqa: T201\n')), 1)
        self.assertEqual(violations('print("x")  # noqa: T201 CLI output for the operator\n'), [])

    def test_services_have_no_unmarked_print(self) -> None:
        found = []
        for path in python_files(*SERVICE_DIRS):
            found += violations(path.read_text(encoding="utf-8"), str(path.relative_to(REPO)))
        self.assertEqual(found, [], "\n".join(found))


if __name__ == "__main__":
    unittest.main()
