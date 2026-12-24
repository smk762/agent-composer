"""Pipeline Lab: a stage reply that arrives after an upstream stage re-ran is stale and is dropped.

Re-running stage 1 (or 2, 3) resets the later stages. A request one of them still had in flight was
built from the old inputs; when it lands it must not set the chain's state, mark its card complete, or
show the download for a run that mixes two input sets.

Runs the page's own resetDownstream() and run functions in node, with stubbed DOM and a fetch whose
replies the scenario releases by hand.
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
};
const char = { name: "Ada", persona: "curious", state: "calm" };
function getSelectedChar() { return char; }
function getContext() { return ["hi"]; }
const states = {};
function setStageState(n, s) { states[n] = s; }
function startTimer() {} function stopTimer() {}
function renderStage1() {} function loadStatus() {}
function apiHeaders() { return {}; }
function stageTopK() { return 5; }
function stageModel() { return ""; }
function alert() {}
const held = [];
let classifyN = 0;
function reply(stage) {
  if (stage === "classify") { classifyN++; return { labels: ["c" + classifyN], scores: [1] }; }
  if (stage === "overlay") return { directive: "old directive", model: "m" };
  if (stage === "brain") return { skeleton: "old skeleton", model: "m" };
}
// Every reply waits until the scenario releases it.
function fetch(url, opts) {
  const stage = url.split("/").pop();
  return new Promise(resolve => held.push({ stage, release: () => {
    if (stage !== "prose") return resolve({ ok: true, json: () => Promise.resolve(reply(stage)) });
    const queue = [new TextEncoder().encode('data: {"token":"old prose"}\n\ndata: [DONE]\n\n')];
    resolve({ ok: true, body: { getReader: () => ({
      read: () => Promise.resolve(queue.length ? { done: false, value: queue.shift() } : { done: true }),
      cancel() {},
    }) } });
  } }));
}
const tick = () => new Promise(r => setImmediate(r));
async function release(stage) {
  const i = held.findIndex(h => h.stage === stage);
  // splice(-1) would release the last request instead, whatever its stage (1d7b9d04eb).
  if (i < 0) throw new Error("no in-flight request for " + stage);
  held.splice(i, 1)[0].release();
  for (let k = 0; k < 10; k++) await tick();
}
"""

_SCENARIO = r"""
(async () => {
  document.getElementById("msgInput").value = "a message";
  let p = runClassify(); await release("classify"); await p;

  // Stage 2 is in flight when the user re-runs stage 1.
  const overlay = runOverlay(); await tick();
  p = runClassify(); await release("classify"); await p;
  await release("overlay"); await overlay;
  const afterOverlay = { directive: _directive, stage2: _runData.stage2, state2: states[2] || "idle" };

  // A full chain is built, then stage 4 is in flight when stage 3 re-runs.
  p = runOverlay(); await release("overlay"); await p;
  p = runBrain(); await release("brain"); await p;
  const prose = runProse(); await tick();
  p = runBrain(); await tick();
  await release("prose"); await prose;
  const afterProse = { stage4: _runData.stage4, state4: states[4] || "idle", dl: (els.dlBtn && els.dlBtn.style.display) || "" };
  await release("brain"); await p;

  process.stdout.write(JSON.stringify({ afterOverlay, afterProse, classify: _classifyResult.labels }));
})().catch(e => {
  // An unhandled rejection would exit without a clear reason; report the scenario error and fail.
  process.stderr.write("scenario error: " + (e && e.stack || e) + "\n");
  process.exit(1);
});
"""


def _after_function(src: str, name: str) -> str:
    """Return *src* after the closing ``}`` of ``function <name>(...) { ... }`` using brace matching."""
    start = src.index(f"function {name}")
    i = src.index("{", start)
    depth = 0
    in_quote: str | None = None
    in_line_comment = False
    in_block_comment = False
    while i < len(src):
        ch = src[i]
        nxt = src[i + 1] if i + 1 < len(src) else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
        elif in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 1
        elif in_quote:
            if ch == "\\":
                i += 1
            elif ch == in_quote:
                in_quote = None
        else:
            if ch == "/" and nxt == "/":
                in_line_comment = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_block_comment = True
                i += 1
            elif ch in ("'", '"', "`"):
                in_quote = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return src[i + 1:]
        i += 1
    raise ValueError(f"unterminated function {name}")


class StaleStageReplyTests(unittest.TestCase):
    @staticmethod
    def _page_script() -> str:
        page = ui.pipeline_ui().body.decode("utf-8")
        reset = page[page.index("function resetDownstream"):page.index("// ---- ModernBERT inline state")]
        run = page[page.index("// ---- pipeline state ----"):page.index("// ---- render stage 1")]
        # The page may declare its stage bookkeeping just above resetDownstream(): take it along.
        head = page[:page.index("function resetDownstream")]
        decl = _after_function(head[head.rindex("// ---- stage state ----"):], "setStageState")
        return _HARNESS + decl + reset + run

    def test_after_function_handles_nested_blocks_and_arbitrary_indentation(self) -> None:
        # pack-agent-composer-9fa3a56234: extraction must not rely on a literal "\n      }\n" indent.
        sample = (
            "  function setStageState(n, s) {\n"
            "      if (s) {\n"
            "        return;\n"
            "      }\n"
            "    const b = '}';\n"
            "  }\n"
            "  const _stageGen = {};\n"
        )
        self.assertEqual(_after_function(sample, "setStageState").strip(), "const _stageGen = {};")

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_extracted_page_script_passes_node_syntax_check(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            js_path = Path(tmp) / "extracted.js"
            js_path.write_text(self._page_script(), encoding="utf-8")
            out = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True, timeout=15)
        self.assertEqual(out.returncode, 0, out.stderr)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_a_reply_for_a_reset_stage_is_dropped(self) -> None:
        script = self._page_script() + _SCENARIO
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), {
            # The overlay built on the first classification never lands after stage 1 re-ran.
            "afterOverlay": {"directive": "", "stage2": None, "state2": "idle"},
            # Nor does prose built on a skeleton stage 3 is replacing, and no download is offered.
            "afterProse": {"stage4": None, "state4": "idle", "dl": "none"},
            "classify": ["c2"],
        })

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_run_all_with_an_empty_message_runs_nothing(self) -> None:
        # A finished classification from an earlier run must not let "Run all" go on to stages 2-4
        # when the message box is now empty (pack-agent-composer-a5ded371d3).
        scenario = r"""
        (async () => {
          document.getElementById("msgInput").value = "a message";
          let p = runClassify(); await release("classify"); await p;
          document.getElementById("msgInput").value = "  ";
          p = runAll(); await p;
          const requested = held.map(h => h.stage);
          const message = (_runData.inputs || {}).message || null;
          document.getElementById("msgInput").value = "a message";
          const control = runAll(); await tick();
          const controlRequested = held.map(h => h.stage);
          process.stdout.write(JSON.stringify({ requested, message, controlRequested }));
        })();
        """
        out = subprocess.run(["node", "-e", self._page_script() + scenario], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), {
            "requested": [], "message": "a message", "controlRequested": ["classify"],
        })

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_release_throws_when_stage_is_not_in_flight(self) -> None:
        scenario = r"""
        (async () => {
          let emptyErr = null;
          try { await release("overlay"); } catch (e) { emptyErr = e.message; }
          fetch("/api/classify");
          let wrongStageErr = null;
          try { await release("overlay"); } catch (e) { wrongStageErr = e.message; }
          process.stdout.write(JSON.stringify({
            emptyErr,
            wrongStageErr,
            remaining: held.map(h => h.stage),
          }));
        })();
        """
        out = subprocess.run(["node", "-e", _HARNESS + scenario], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), {
            "emptyErr": "no in-flight request for overlay",
            "wrongStageErr": "no in-flight request for overlay",
            "remaining": ["classify"],
        })


    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_run_all_stops_when_a_manual_run_takes_a_stage_over(self) -> None:
        # pack-agent-composer-68ccca787b: runAll() only checked that a result existed, so it went on
        # to stage 2 with the classification a manual stage-1 run produced from other inputs.
        scenario = r"""
(async () => {
  document.getElementById("msgInput").value = "a message";
  _runTarget = "all";
  const chain = runAll(); await tick();
  _runTarget = 1;
  const manual = runClassify(); await tick();
  held.push(held.shift());    // the manual run's reply lands first, then the chain's (stale) one
  await release("classify");
  await release("classify");
  await manual; await chain;
  process.stdout.write(JSON.stringify({ pending: held.map(h => h.stage), classify: _classifyResult.labels }));
})();
"""
        out = subprocess.run(["node", "-e", self._page_script() + scenario],
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), {"pending": [], "classify": ["c1"]})


if __name__ == "__main__":
    unittest.main()
