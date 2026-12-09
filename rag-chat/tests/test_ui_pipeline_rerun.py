"""Pipeline Lab: stages 2-4 run on the inputs stage 1 classified. Editing the character, turns or
message after stage 1 and re-running a later stage must not send the edited values, or the stages
mix inputs and "Download run" pairs their outputs with inputs they were not generated from.

Runs the page's own run functions and downloadRun() in node with stubbed DOM and fetch.
"""

import json
import shutil
import subprocess
import unittest

from app.routers import ui

_HARNESS = r"""
let _runTarget = null;
const DEFAULT_MODEL = "m";
const els = {};
const document = {
  getElementById: id => (els[id] = els[id] || { style: {}, textContent: "", value: "", focus() {} }),
  createElement: () => ({ click() {} }),
};
let char = { name: "Ada", persona: "curious", state: "calm" }, turns = ["hi"];
function getSelectedChar() { return char; }
function getContext() { return turns.slice(); }
function charName() { return getSelectedChar().name || "Character"; }
function charPersona() { return getSelectedChar().persona || ""; }
function charState() { return getSelectedChar().state || ""; }
function resetDownstream() {}
const _stageGen = [0, 0, 0, 0, 0];  // the page's per-stage reset counters (resetDownstream is stubbed)
function setStageState() {}
function startTimer() {} function stopTimer() {}
function renderStage1() {} function loadStatus() {}
function apiHeaders() { return {}; }
function stageTopK() { return 5; }
function stageModel() { return ""; }
function alert() {}
const sent = {};
const replies = {
  classify: { labels: ["warm"], scores: [1] },
  overlay: { directive: "be warm", model: "m" },
  brain: { skeleton: "greet", model: "m" },
};
function fetch(url, opts) {
  const stage = url.split("/").pop();
  sent[stage] = JSON.parse(opts.body);
  if (stage !== "prose") return Promise.resolve({ ok: true, json: () => Promise.resolve(replies[stage]) });
  const queue = [new TextEncoder().encode('data: {"token":"Hello"}\n\ndata: [DONE]\n\n')];
  return Promise.resolve({ ok: true, body: { getReader: () => ({
    read: () => Promise.resolve(queue.length ? { done: false, value: queue.shift() } : { done: true }),
  }) } });
}
let exported = null;
class Blob { constructor(parts) { exported = JSON.parse(parts.join("")); } }
const URL = { createObjectURL: () => "blob:x", revokeObjectURL() {} };
function setTimeout() {}
"""

_SCENARIO = r"""
(async () => {
  document.getElementById("msgInput").value = "first message";
  await runClassify();
  // The user edits every input after stage 1, then runs the later stages one by one.
  char = { name: "Bob", persona: "grumpy", state: "tired" };
  turns = ["other"];
  document.getElementById("msgInput").value = "edited message";
  await runOverlay();
  await runBrain();
  await runProse();
  downloadRun();
  process.stdout.write(JSON.stringify({
    overlay: [sent.overlay.character_name, sent.overlay.character_persona, sent.overlay.character_state, sent.overlay.turns],
    brain: [sent.brain.character_name, sent.brain.character_persona, sent.brain.character_state, sent.brain.turns, sent.brain.message],
    prose: [sent.prose.character_name, sent.prose.turns, sent.prose.message],
    exported: { character: exported.character, turns: exported.turns, message: exported.message, stage4: exported.stage4.response },
  }));
})();
"""


class StageRerunTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_later_stages_use_the_inputs_stage_1_ran_on(self) -> None:
        page = ui.pipeline_ui().body.decode("utf-8")
        run = page[page.index("// ---- pipeline state ----"):page.index("// ---- render stage 1")]
        script = _HARNESS + run + _SCENARIO
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertEqual(json.loads(out), {
            "overlay": ["Ada", "curious", "calm", ["hi"]],
            "brain": ["Ada", "curious", "calm", ["hi"], "first message"],
            "prose": ["Ada", ["hi"], "first message"],
            "exported": {
                "character": {"name": "Ada", "persona": "curious", "state": "calm"},
                "turns": ["hi"],
                "message": "first message",
                "stage4": "Hello",
            },
        })


if __name__ == "__main__":
    unittest.main()
