"""Pipeline Lab: a superseded stage-4 run must not stop the timer of the run that replaced it.

runProse() stops the shared elapsed-time timer in its finally block. A stream that was superseded
(a newer stage-4 run bumped the generation) still reaches that finally, so the older run used to
freeze the newer run's timer while it was still running. Only the current run may stop it.

Runs the page's own resetDownstream() and runProse() in node, with stubbed DOM and a fetch whose
replies the scenario releases by hand (same harness as test_ui_pipeline_stale.py).
"""

import json
import shutil
import subprocess
import unittest

from app.routers import ui
from tests.test_ui_pipeline_stale import _HARNESS

# The page's timer is replaced by a flag so the scenario can see whether it is still running.
_TIMER = r"""
let timerOn = false;
function startTimer() { timerOn = true; }
function stopTimer() { timerOn = false; }
"""

_SCENARIO = r"""
(async () => {
  document.getElementById("msgInput").value = "a message";
  _directive = "d"; _skeleton = "s";
  startTimer();
  // Run A is superseded by run B, which is still in flight when A's stream ends.
  const a = runProse(); await tick();
  const b = runProse(); await tick();
  await release("prose"); await a;
  const afterStale = timerOn;
  await release("prose"); await b;
  process.stdout.write(JSON.stringify({ afterStale, afterNewest: timerOn }));
})();
"""


class SupersededProseTimerTests(unittest.TestCase):
    @staticmethod
    def _page_script() -> str:
        page = ui.pipeline_ui().body.decode("utf-8")
        reset = page[page.index("function resetDownstream"):page.index("// ---- ModernBERT inline state")]
        run = page[page.index("// ---- pipeline state ----"):page.index("// ---- render stage 1")]
        head = page[:page.index("function resetDownstream")]
        decl = head[head.rindex("// ---- stage state ----"):]
        decl = decl[decl.index("function setStageState"):]
        decl = decl[decl.index("\n      }\n") + len("\n      }\n"):]
        return _HARNESS + _TIMER + decl + reset + run

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_a_superseded_prose_run_leaves_the_newer_timer_running(self) -> None:
        script = self._page_script() + _SCENARIO
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), {
            # The superseded run ends while the newer one is still streaming: its timer keeps running.
            "afterStale": True,
            # The current run ends, so it stops the timer.
            "afterNewest": False,
        })
