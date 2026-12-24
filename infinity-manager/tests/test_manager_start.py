"""Cold start: a cancelled or unfinished boot must not be treated as ready."""
import asyncio
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import manager  # noqa: E402


class _FakeProc:
    def __init__(self) -> None:
        self.returncode = None
        self.pid = 4242

    async def wait(self) -> int:
        self.returncode = 0
        return 0


class CancelledStartTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._saved_process = manager._process
        self._saved_timeout = manager.STARTUP_TIMEOUT_S
        self._saved_ready = getattr(manager, "_ready", False)
        manager._process = None
        if hasattr(manager, "_ready"):
            manager._ready = False
        manager.STARTUP_TIMEOUT_S = 5
        self.spawns = 0
        self.spawned: list[_FakeProc] = []

        async def fake_spawn(*_args, **_kwargs):
            self.spawns += 1
            proc = _FakeProc()
            self.spawned.append(proc)
            return proc

        killpg_patch = mock.patch.object(manager.os, "killpg")
        self._patches = [
            mock.patch.object(manager.asyncio, "create_subprocess_exec", side_effect=fake_spawn),
            killpg_patch,
        ]
        self._patches[0].start()
        self.killpg = killpg_patch.start()
        for p in self._patches:
            self.addCleanup(p.stop)

    async def asyncTearDown(self) -> None:
        if manager._process is not None and manager._process.returncode is None:
            manager._process.returncode = 0
        manager._process = self._saved_process
        manager.STARTUP_TIMEOUT_S = self._saved_timeout
        if hasattr(manager, "_ready"):
            manager._ready = self._saved_ready

    async def test_cancelled_cold_start_stops_the_child(self) -> None:
        # pack-agent-composer-c0a569ad97 / ac16bcec77: cancel during the readiness
        # wait used to leave a live child that the next start treated as ready.
        started = asyncio.Event()

        async def never_ready() -> bool:
            started.set()
            await asyncio.sleep(30)
            return False

        with mock.patch.object(manager, "_is_ready", side_effect=never_ready):
            task = asyncio.create_task(manager._start_locked())
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertFalse(manager._running())
        self.assertEqual(self.spawns, 1)
        self.assertEqual(len(self.spawned), 1)
        self.assertTrue(
            any(call.args and call.args[0] == self.spawned[0].pid for call in self.killpg.call_args_list),
            f"expected os.killpg to signal child pid {self.spawned[0].pid}, got {self.killpg.call_args_list}",
        )
        self.assertIsNotNone(self.spawned[0].returncode)

        ready_after = {"n": 0}

        async def ready_on_second_poll() -> bool:
            ready_after["n"] += 1
            return ready_after["n"] >= 2

        with mock.patch.object(manager, "_is_ready", side_effect=ready_on_second_poll):
            await manager._start_locked()

        self.assertEqual(self.spawns, 2)
        self.assertGreaterEqual(ready_after["n"], 2)
        self.assertTrue(manager._running())

    async def test_unready_live_child_is_not_treated_as_started(self) -> None:
        manager._process = _FakeProc()
        if hasattr(manager, "_ready"):
            manager._ready = False
        polls = {"n": 0}

        async def becomes_ready() -> bool:
            polls["n"] += 1
            return polls["n"] >= 2

        with mock.patch.object(manager, "_is_ready", side_effect=becomes_ready):
            await manager._start_locked()

        self.assertGreaterEqual(polls["n"], 2)
        self.assertEqual(self.spawns, 0)


if __name__ == "__main__":
    unittest.main()
