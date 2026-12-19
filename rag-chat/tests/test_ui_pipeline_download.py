"""Pipeline Lab: "Download run" exports the inputs the run started from, not whatever the form holds
when the button is clicked.

Runs the page's own runClassify() and downloadRun() in node with stubbed DOM and fetch.
"""

import json
import shutil
import subprocess
import unittest

from app.routers import ui

_HARNESS = r"""
let _classifyResult = null, _runData = {}, _runTarget = null;
const els = {};
const document = {
  getElementById: id => (els[id] = els[id] || { style: {}, textContent: "", value: "", focus() {} }),
  createElement: () => ({ click() {} }),
};
let char = { name: "Ada", persona: "curious", state: "calm" }, turns = ["hi"];
function getSelectedChar() { return char; }
function getContext() { return turns.slice(); }
function resetDownstream() { _runData.stage1 = null; }
const _stageGen = [0, 0, 0, 0, 0];  // the page's per-stage reset counters (resetDownstream is stubbed)
function setStageState() {}
function startTimer() {} function stopTimer() {}
function beginRun() {} function endRun() {}  // the page's run counter, stubbed like the timer
function showErr() {} function renderStage1() {} function loadStatus() {}
function apiHeaders() { return {}; }
function stageTopK() { return 5; }
function fetch() { return Promise.resolve({ ok: true, json: () => Promise.resolve({ labels: ["warm"], scores: [1] }) }); }
let exported = null;
class Blob { constructor(parts) { exported = JSON.parse(parts.join("")); } }
const URL = { createObjectURL: () => "blob:x", revokeObjectURL() {} };
function setTimeout() {}
"""

_SCENARIO = r"""
(async () => {
  document.getElementById("msgInput").value = "first message";
  await runClassify();
  // The user edits every input after the run, then downloads.
  char = { name: "Bob", persona: "grumpy", state: "tired" };
  turns = ["other"];
  document.getElementById("msgInput").value = "edited message";
  downloadRun();
  process.stdout.write(JSON.stringify({ character: exported.character, turns: exported.turns, message: exported.message }));
})();
"""


class DownloadRunTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_download_exports_the_inputs_the_run_used(self) -> None:
        page = ui.pipeline_ui().body.decode("utf-8")
        classify = page[page.index("async function runClassify()"):page.index("async function runOverlay()")]
        download = page[page.index("function downloadRun()"):page.index("// ---- render stage 1")]
        script = _HARNESS + classify + download + _SCENARIO
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertEqual(json.loads(out), {
            "character": {"name": "Ada", "persona": "curious", "state": "calm"},
            "turns": ["hi"],
            "message": "first message",
        })


if __name__ == "__main__":
    unittest.main()
