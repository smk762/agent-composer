"""tests/bombadil/reached.py: a UI run that never got to what its properties are about fails."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location("reached", Path(__file__).parent / "bombadil" / "reached.py")
reached = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(reached)


class ReachedTests(unittest.TestCase):
    def _run(self, *states: dict) -> tuple[int, str]:
        """Exit code and stderr for a trace whose states carry these ``seen`` counts."""
        lines = [json.dumps({"snapshots": [{"value": None}, {"value": "Wait"}, {"value": {"seen": seen}}]})
                 for seen in states]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as trace:
            trace.write("\n".join(lines))
            trace.flush()
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                return reached.main(trace.name), err.getvalue()

    def test_events_count_wherever_in_the_run_they_happened(self) -> None:
        half = len(reached.REQUIRED) // 2
        states = [dict.fromkeys(reached.REQUIRED[:half], 1), dict.fromkeys(reached.REQUIRED[half:], 2)]
        self.assertEqual(self._run(*states), (0, ""))

    def test_one_event_never_seen_fails_and_is_named(self) -> None:
        for event in reached.REQUIRED:
            code, err = self._run({e: 1 for e in reached.REQUIRED if e != event})
            self.assertEqual(code, 1, event)
            self.assertIn(event, err)

    def test_an_empty_run_fails(self) -> None:
        self.assertEqual(self._run()[0], 1)
