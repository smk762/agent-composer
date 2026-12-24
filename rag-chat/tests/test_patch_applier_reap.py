"""Timeouts in patch_applier must kill the process group and close pipes."""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from app.repair.patch_applier import _kill_and_reap, _run_bounded


_CHILD = r"""
import os, sys, time
pid_path = sys.argv[1]
child = os.fork()
if child == 0:
    time.sleep(30)
    os._exit(0)
with open(pid_path, "w", encoding="utf-8") as fh:
    fh.write(str(child))
time.sleep(30)
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class ReapTests(unittest.TestCase):
    def test_timeout_kills_grandchild(self) -> None:
        # pack-agent-composer-6a69ceadc9: kill() of git apply left a grandchild running.
        with tempfile.TemporaryDirectory() as tmp:
            pid_path = Path(tmp) / "grandchild.pid"
            with self.assertRaises(RuntimeError) as ctx:
                _run_bounded(
                    [sys.executable, "-c", _CHILD, str(pid_path)],
                    cwd=Path(tmp),
                    timeout=0.4,
                )
            self.assertIn("timed out", str(ctx.exception))
            deadline = time.time() + 2
            pid = None
            while time.time() < deadline:
                if pid_path.exists() and pid_path.read_text().strip():
                    pid = int(pid_path.read_text().strip())
                    break
                time.sleep(0.05)
            self.assertIsNotNone(pid)
            self.addCleanup(lambda p=pid: os.kill(p, 9) if _alive(p) else None)
            deadline = time.time() + 2
            while time.time() < deadline and _alive(pid):
                time.sleep(0.05)
            self.assertFalse(_alive(pid), f"grandchild {pid} survived the timeout kill")

    def test_failed_reap_still_closes_pipes(self) -> None:
        # pack-agent-composer-bfebdd5ed0: a second wait timeout used to leave pipes open.
        proc = mock.Mock()
        proc.pid = 999999
        proc.stdin = mock.Mock()
        proc.stdout = mock.Mock()
        proc.stderr = mock.Mock()
        proc.communicate.side_effect = __import__("subprocess").TimeoutExpired(cmd="x", timeout=0.1)
        proc.wait.side_effect = __import__("subprocess").TimeoutExpired(cmd="x", timeout=0.1)
        with mock.patch("app.repair.patch_applier.os.killpg"):
            _kill_and_reap(proc, 0.1)
        proc.stdin.close.assert_called()
        proc.stdout.close.assert_called()
        proc.stderr.close.assert_called()

    def test_an_unkillable_child_is_killed_and_waited_for_once(self) -> None:
        # pack-agent-composer-b9484e51b1: the finally block repeated the kill and its wait.
        expired = subprocess.TimeoutExpired(cmd="x", timeout=0.1)
        proc = mock.Mock(pid=999999)
        proc.poll.return_value = None
        proc.communicate.side_effect = expired
        proc.wait.side_effect = expired
        with mock.patch("app.repair.patch_applier.subprocess.Popen", return_value=proc), \
                mock.patch("app.repair.patch_applier.os.killpg") as killpg, \
                self.assertRaisesRegex(RuntimeError, "did not exit after kill"):
            _run_bounded(["git", "apply"], cwd=Path("."), timeout=0.1)
        killpg.assert_called_once()
        proc.wait.assert_called_once()


if __name__ == "__main__":
    unittest.main()
