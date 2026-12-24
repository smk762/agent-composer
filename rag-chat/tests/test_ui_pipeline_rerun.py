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
  getElementById: id => (els[id] = els[id] || { style: {}, textContent: "", value: "", focus() {},
                                               classList: new Set() }),
  createElement: () => ({ click() {} }),
};
let char = { name: "Ada", persona: "curious", state: "calm" }, turns = ["hi"];
function getSelectedChar() { return char; }
function getContext() { return turns.slice(); }
function charName() { return getSelectedChar().name || "Character"; }
function charPersona() { return getSelectedChar().persona || ""; }
function charState() { return getSelectedChar().state || ""; }
// setStageState, _stageGen and resetDownstream are the page's own (111ae131d7): a stub would let a
// broken reset pass. Set.prototype.remove/contains stand in for DOMTokenList.
Set.prototype.remove = function (...xs) { xs.forEach(x => this.delete(x)); };
Set.prototype.contains = Set.prototype.has;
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
function pipelineStage(url) {
  const stage = new URL(url, "http://x").pathname.replace(/\/+$/, "").split("/").pop();
  if (stage !== "classify" && stage !== "overlay" && stage !== "brain" && stage !== "prose") {
    throw new Error("unrecognized pipeline URL: " + url);
  }
  return stage;
}
function fetch(url, opts) {
  const stage = pipelineStage(url);
  sent[stage] = JSON.parse(opts.body);
  if (stage !== "prose") return Promise.resolve({ ok: true, json: () => Promise.resolve(replies[stage]) });
  const queue = [new TextEncoder().encode('data: {"token":"Hello"}\n\ndata: [DONE]\n\n')];
  return Promise.resolve({ ok: true, body: { getReader: () => ({
    read: () => Promise.resolve(queue.length ? { done: false, value: queue.shift() } : { done: true }),
  }) } });
}
let exported = null;
class Blob { constructor(parts) { exported = JSON.parse(parts.join("")); } }
URL.createObjectURL = () => "blob:x";
URL.revokeObjectURL = () => {};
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
        stages = page[page.index("// ---- stage state ----"):page.index("// ---- ModernBERT inline state")]
        script = _HARNESS + stages + run + _SCENARIO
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


    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_rerunning_a_stage_clears_everything_after_it(self) -> None:
        # pack-agent-composer-111ae131d7: with resetDownstream stubbed, nothing checked the reset.
        page = ui.pipeline_ui().body.decode("utf-8")
        run = page[page.index("// ---- pipeline state ----"):page.index("// ---- render stage 1")]
        stages = page[page.index("// ---- stage state ----"):page.index("// ---- ModernBERT inline state")]
        scenario = r"""
(async () => {
  document.getElementById("msgInput").value = "first message";
  await runClassify(); await runOverlay(); await runBrain(); await runProse();
  const before = { gen: _stageGen.slice(), stage4: !!_runData.stage4, card4: [...els.stage4Card.classList] };
  replies.overlay = new Promise(() => {});  // stage 2 re-runs and stays in flight
  runOverlay();
  process.stdout.write(JSON.stringify({ before, after: {
    gen: _stageGen.slice(), stage1: !!_runData.stage1, stage3: _runData.stage3, stage4: _runData.stage4,
    skeleton: _skeleton, cards: [2, 3, 4].map(n => [...els["stage" + n + "Card"].classList]),
    dl: els.dlBtn.style.display } }));
})();
"""
        out = subprocess.run(["node", "-e", _HARNESS + stages + run + scenario],
                             capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertEqual(json.loads(out), {
            "before": {"gen": [0, 1, 2, 3, 4], "stage4": True, "card4": ["complete"]},
            # Stage 2 and everything after it reset once more; stage 1 is untouched.
            "after": {"gen": [0, 1, 3, 4, 5], "stage1": True, "stage3": None, "stage4": None, "skeleton": "",
                      "cards": [["running"], [], []], "dl": "none"},
        })

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_fetch_stub_keys_stages_from_the_path_not_the_url_tail(self) -> None:
        # pack-agent-composer-e4f870d6ee: url.split("/").pop() keeps a query string or trailing slash,
        # so sent.prose would miss and the stream stub would never run.
        script = _HARNESS + r"""
(async () => {
  await fetch("/api/pipeline/classify?stream=1", { body: JSON.stringify({ stage: "classify" }) });
  await fetch("/api/pipeline/overlay/", { body: JSON.stringify({ stage: "overlay" }) });
  await fetch("/api/pipeline/brain?x=1", { body: JSON.stringify({ stage: "brain" }) });
  const prose = await fetch("/api/pipeline/prose?stream=1", { body: JSON.stringify({ stage: "prose" }) });
  let unknown = "";
  try { await fetch("/api/pipeline/status", { body: "{}" }); }
  catch (err) { unknown = String(err.message || err); }
  process.stdout.write(JSON.stringify({
    keys: Object.keys(sent).sort(),
    proseHasBody: !!(prose && prose.body),
    unknown,
  }));
})();
"""
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertEqual(json.loads(out), {
            "keys": ["brain", "classify", "overlay", "prose"],
            "proseHasBody": True,
            "unknown": "unrecognized pipeline URL: /api/pipeline/status",
        })


if __name__ == "__main__":
    unittest.main()
