"""INFINITY_EXTRA_ARGS is split like a shell command line (pack-agent-composer-c59751feea).

It is read at import, so each case imports manager afresh in a child interpreter.
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

SERVICE = Path(__file__).resolve().parents[1]


class ExtraArgsTests(unittest.TestCase):
    def test_quotes_and_any_whitespace_are_honoured(self) -> None:
        for raw, args in (
            ("--batch-size 8", ["--batch-size", "8"]),
            ("--served-model-name 'my model'\t--batch-size  8", ["--served-model-name", "my model", "--batch-size", "8"]),
            ("", []),
        ):
            with self.subTest(raw=raw):
                done = subprocess.run(
                    [sys.executable, "-c", "import json, manager; print(json.dumps(manager.EXTRA_ARGS))"],
                    cwd=SERVICE, capture_output=True, text=True, timeout=60, env={**os.environ, "INFINITY_EXTRA_ARGS": raw},
                )
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(json.loads(done.stdout), args)


    def test_an_unbalanced_quote_names_the_setting(self) -> None:
        done = subprocess.run([sys.executable, "-c", "import manager"], cwd=SERVICE, capture_output=True, text=True,
                              timeout=60, env={**os.environ, "INFINITY_EXTRA_ARGS": "--served-model-name 'my model"})
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("INFINITY_EXTRA_ARGS", done.stderr.strip().splitlines()[-1])


if __name__ == "__main__":
    unittest.main()
