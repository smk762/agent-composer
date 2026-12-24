"""Pipeline Lab, stage 4: a prose stream that closes before the server's [DONE] sentinel (dropped
connection, proxy timeout) is an error, not a shorter answer, so the partial prose is not kept; a
last line that arrives without a trailing newline is still parsed.

Runs the page's own runProse() in node with a stubbed fetch stream.
"""

import json
import shutil
import subprocess
import unittest

from app.routers import ui

_HARNESS = r"""
const states = [], errors = [];
let _directive = "d", _skeleton = "s", _runData = {};
const DEFAULT_MODEL = "m";
const els = {};
const document = { getElementById: id => (els[id] = els[id] || { style: {}, textContent: "", value: "" }) };
function resetDownstream() {}
const _stageGen = [0, 0, 0, 0, 0];  // the page's per-stage reset counters (resetDownstream is stubbed)
function setStageState(n, s) { states.push(s); }
function showErr(id, msg) { errors.push(msg); }
function apiHeaders() { return {}; }
function charName() { return "c"; }
function runInputs() { return { name: "c", turns: [], message: "" }; }
function getContext() { return []; }
function stageModel() { return ""; }
function stopTimer() {}
function beginRun() {} function endRun() {}  // the page's run counter, stubbed like the timer
function alert() {}
let chunks = [];
function fetch() {
  const enc = new TextEncoder();
  const queue = chunks.map(c => enc.encode(c));
  return Promise.resolve({ ok: true, body: { getReader: () => ({
    read: () => Promise.resolve(queue.length ? { done: false, value: queue.shift() } : { done: true }),
  }) } });
}
"""

_SCENARIO = r"""
(async () => {
  const out = {};
  const tok = t => 'data: ' + JSON.stringify({ token: t }) + '\n\n';
  chunks = [tok("Hello"), tok(" wor")];               // connection drops: no [DONE]
  await runProse();
  out.truncated = { state: states[states.length - 1], kept: !!_runData.stage4, errors: errors.length };
  states.length = 0; errors.length = 0; _runData = {};
  chunks = [tok("Hello"), tok(" world"), 'data: [DONE]\n\n'];
  await runProse();
  out.complete = { state: states[states.length - 1], kept: _runData.stage4 && _runData.stage4.response, errors: errors.length };
  process.stdout.write(JSON.stringify(out));
})();
"""

_UNTERMINATED = r"""
(async () => {
  const out = {};
  const tok = t => 'data: ' + JSON.stringify({ token: t }) + '\n\n';
  chunks = [tok("Hello"), 'data: ' + JSON.stringify({ token: " world" }) + '\ndata: [DONE]'];
  await runProse();
  out.done = { state: states[states.length - 1], kept: _runData.stage4 && _runData.stage4.response, errors: errors.length };
  states.length = 0; errors.length = 0; _runData = {};
  chunks = [tok("Hello"), 'data: ' + JSON.stringify({ token: " world" })];   // no [DONE]: still cut short
  await runProse();
  out.token = { state: states[states.length - 1], kept: !!_runData.stage4, errors: errors.length };
  process.stdout.write(JSON.stringify(out));
})();
"""


class ProseStreamTests(unittest.TestCase):
    def setUp(self) -> None:
        page = ui.pipeline_ui().body.decode("utf-8")
        self.fn = page[page.index("async function runProse()"):page.index("async function runAll()")]

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_stream_without_done_is_an_error(self) -> None:
        script = _HARNESS + self.fn + _SCENARIO
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertEqual(json.loads(out), {
            "truncated": {"state": "error", "kept": False, "errors": 1},
            "complete": {"state": "complete", "kept": "Hello world", "errors": 0},
        })

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_last_line_without_a_newline_is_parsed(self) -> None:
        # The final token and the [DONE] sentinel arrive with no trailing newline: the response is
        # complete, not cut short, and the last token is kept.
        script = _HARNESS + self.fn + _UNTERMINATED
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertEqual(json.loads(out), {
            "done": {"state": "complete", "kept": "Hello world", "errors": 0},
            "token": {"state": "error", "kept": False, "errors": 1},
        })

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_stale_reader_cancel_rejection_is_caught(self) -> None:
        # pack-agent-composer-c54421007b: cancelling a stale stream whose reader.cancel() rejects
        # must not trigger an unhandled promise rejection.
        scenario = r"""
let unhandled = 0;
process.on("unhandledRejection", () => { unhandled += 1; });
let cancelCalled = false;
function fetch() {
  return Promise.resolve({
    ok: true,
    body: {
      getReader: () => ({
        read: () => {
          _stageGen[4] += 1;  // run goes stale while awaiting read()
          return Promise.resolve({ done: false, value: new TextEncoder().encode("data: {}\n\n") });
        },
        cancel: () => {
          cancelCalled = true;
          return Promise.reject(new Error("stream already locked"));
        },
      }),
    },
  });
}
(async () => {
  await runProse();
  await new Promise(r => setTimeout(r, 20));
  process.stdout.write(JSON.stringify({ cancelCalled, unhandled }));
})();
"""
        script = _HARNESS + self.fn + scenario
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), {"cancelCalled": True, "unhandled": 0})


if __name__ == "__main__":
    unittest.main()
