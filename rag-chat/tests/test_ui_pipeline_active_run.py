"""Pipeline Lab: while a run is in flight, the Run controls are disabled and the timer keeps running.

A Run-all is still streaming stage 4 when the user starts stage 1 from the config modal. Before the fix,
the stage-1 run reset the timer's owner (stopTimer in its finally, keyed on _runTarget) and nothing
stopped the second run, so the timer stopped mid-run and the Run buttons still looked usable.

Runs the page's own functions in node with stubbed DOM, timers and fetch (pack-agent-composer-cf3dce3403).
"""

import json
import shutil
import subprocess
import unittest

from app.routers import ui

_HARNESS = r"""
const DEFAULT_MODEL = "m";
const els = {};
const enc = s => new TextEncoder().encode(s);
const document = {
  getElementById: id => (els[id] = els[id] || {
    style: {}, textContent: "", value: "", disabled: false, focus() {},
    classList: { s: new Set(), add(x) { this.s.add(x); }, remove(...xs) { xs.forEach(x => this.s.delete(x)); },
                 contains(x) { return this.s.has(x); } },
  }),
  createElement: () => ({ click() {} }),
  addEventListener() {},
};
const localStorage = { getItem: () => null, setItem() {} };
let char = { name: "Ada", persona: "curious", state: "calm" };
function getSelectedChar() { return char; }
function getContext() { return ["hi"]; }
function stageTopK() { return 5; }
function stageModel() { return ""; }
function apiHeaders() { return {}; }
function alert() {}
function renderStage1() {} function loadStatus() {}
function setTimeout() {}
let timerOn = false;
function startTimer() { timerOn = true; }
function stopTimer() { timerOn = false; }
const calls = [];
const replies = {
  classify: { labels: ["warm"], scores: [1] },
  overlay: { directive: "be warm", model: "m" },
  brain: { skeleton: "greet", model: "m" },
};
let releaseProse = null;
function fetch(url) {
  const stage = url.split("/").pop();
  calls.push(stage);
  if (stage !== "prose") return Promise.resolve({ ok: true, json: () => Promise.resolve(replies[stage]) });
  // Prose streams one token, then holds the stream open until the scenario releases it.
  const gate = new Promise(r => { releaseProse = r; });
  let reads = 0;
  return Promise.resolve({ ok: true, body: { getReader: () => ({
    read: () => {
      reads++;
      if (reads === 1) return Promise.resolve({ done: false, value: enc('data: {"token":"Hi"}\n\n') });
      if (reads === 2) return gate.then(() => ({ done: false, value: enc("data: [DONE]\n\n") }));
      return Promise.resolve({ done: true });
    },
  }) } });
}
class Blob { constructor() {} }
const URL = { createObjectURL: () => "blob:x", revokeObjectURL() {} };
"""

_SCENARIO = r"""
(async () => {
  const tick = () => new Promise(r => setImmediate(r));
  const until = async cond => { for (let i = 0; i < 500 && !cond(); i++) await tick(); };
  const btns = () => ({ run1Disabled: els.run1Btn.disabled, runAllDisabled: els.runAllBtn.disabled });
  document.getElementById("msgInput").value = "a message";
  const chain = runAll();
  await until(() => calls.includes("prose"));
  const during = { timerOn, ...btns() };
  // The user starts stage 1 from the config modal while stage 4 still streams: confirmRun() runs it.
  _runTarget = 1;
  confirmRun();
  await tick();
  const afterClick = { classifyCalls: calls.filter(s => s === "classify").length, timerOn };
  releaseProse();
  await chain;
  process.stdout.write(JSON.stringify({ during, afterClick, timerOnEnd: timerOn, after: btns() }));
})();
"""


class ActiveRunTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_run_controls_and_timer_hold_while_a_run_is_in_flight(self) -> None:
        page = ui.pipeline_ui().body.decode("utf-8")
        stages = page[page.index("// ---- stage state ----"):page.index("// ---- ModernBERT inline state")]
        run = page[page.index("// ---- config modal ----"):page.index("// ---- render stage 1")]
        script = _HARNESS + stages + run + _SCENARIO
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), {
            "during": {"timerOn": True, "run1Disabled": True, "runAllDisabled": True},
            "afterClick": {"classifyCalls": 1, "timerOn": True},
            "timerOnEnd": False,
            "after": {"run1Disabled": False, "runAllDisabled": False},
        })


if __name__ == "__main__":
    unittest.main()
