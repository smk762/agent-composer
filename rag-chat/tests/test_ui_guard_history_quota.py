"""Guard tester: a full localStorage doesn't report a finished check as "Request failed", and the
history shown matches what was stored (pack-agent-composer-5efa8a3148). Runs the page's own check
handler in node with stubbed DOM, fetch and a 2-entry localStorage."""

import json
import shutil
import subprocess
import unittest
from unittest import mock

from app.routers import ui

_HARNESS = r"""
const el = () => ({ textContent: "", innerHTML: "", value: "", className: "", disabled: false, style: {},
                    files: null, addEventListener(ev, fn) { this.handler = fn; } });
const checkBtn = el(), inputEl = el(), imageEl = el(), statusEl = el(), resultBox = el(), roleEl = el(),
      thinkingEl = el(), policyEl = el(), verdictEl = el(), ruleRow = el(), ruleEl = el(), whyRow = el(),
      whyEl = el(), metaEl = el(), rawEl = el(), rawRow = el();
inputEl.value = "hello";
const store = {};
const localStorage = {
  setItem(k, v) { if (JSON.parse(v).length > 2) throw new Error("QuotaExceededError"); store[k] = v; },
  removeItem(k) { delete store[k]; },
};
let history = [{ input: "old1" }, { input: "old2" }];
let rendered = null;
function renderHistory() { rendered = history.map(h => h.input); }
function esc(s) { return String(s); }
function authHeaders(h) { return h; }
function getConversation() { return null; }
async function readFile() { return ""; }
function fetch() {
  return Promise.resolve({ ok: true, json: () => Promise.resolve(
    { safe: true, verdict: "safe", model: "m", elapsed_ms: 1, thinking: "fast" }) });
}
"""

_SCENARIO = r"""
(async () => {
  await checkBtn.handler();
  process.stdout.write(JSON.stringify({
    status: statusEl.textContent,
    shown: rendered,
    stored: JSON.parse(store.guard_history || "[]").map(h => h.input),
  }));
})();
"""


def _inject_once(src: str, target: str, replacement: str) -> str:
    """Replace *target* with *replacement* exactly once, failing instead of passing vacuously."""
    count = src.count(target)
    if count != 1:
        raise AssertionError(f"expected target once in harness, found {count}: {target!r}")
    return src.replace(target, replacement, 1)


class GuardHistoryQuotaTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_a_full_store_keeps_the_result_and_trims_the_history(self) -> None:
        with mock.patch.object(ui, "WHISPER_URL", "http://whisper"), mock.patch.object(ui, "TTS_URL", "http://tts"):
            page = ui.guard_ui().body.decode("utf-8")
        start = page.index('checkBtn.addEventListener("click"')
        end = page.index("function renderHistory()", start)
        out = subprocess.run(["node", "-e", _HARNESS + page[start:end] + _SCENARIO],
                             capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertEqual(json.loads(out), {"status": "", "shown": ["hello", "old1"], "stored": ["hello", "old1"]})

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_persisted_history_omits_raw_and_policy(self) -> None:
        # pack-agent-composer-7c0eb73b8a: raw model output and custom policy text must not be written to localStorage.
        with mock.patch.object(ui, "WHISPER_URL", "http://whisper"), mock.patch.object(ui, "TTS_URL", "http://tts"):
            page = ui.guard_ui().body.decode("utf-8")
        start = page.index('checkBtn.addEventListener("click"')
        end = page.index("function renderHistory()", start)
        harness = _inject_once(
            _HARNESS,
            '{ safe: true, verdict: "safe", model: "m", elapsed_ms: 1, thinking: "fast" }',
            '{ safe: true, verdict: "safe", model: "m", elapsed_ms: 1, thinking: "fast", raw: "SENSITIVE_RAW" }',
        ) + '\nlet defaultPolicy = "";\npolicyEl.value = "SECRET_POLICY";\nhistory = [];\n'
        scenario = r"""
(async () => {
  await checkBtn.handler();
  process.stdout.write(JSON.stringify({
    stored: JSON.parse(store.guard_history || "[]"),
    inMemoryPolicy: history[0] ? history[0].policy : null,
    rawShown: rawEl.textContent,
  }));
})();
"""
        out = subprocess.run(["node", "-e", harness + page[start:end] + scenario],
                             capture_output=True, text=True, check=True, timeout=30).stdout
        res = json.loads(out)
        self.assertEqual(len(res["stored"]), 1)
        self.assertEqual(res["rawShown"], "SENSITIVE_RAW")
        self.assertNotIn("raw", res["stored"][0])
        self.assertNotIn("policy", res["stored"][0])
        self.assertEqual(res["inMemoryPolicy"], "SECRET_POLICY")

    def test_inject_once_raises_when_target_missing(self) -> None:
        with self.assertRaises(AssertionError):
            _inject_once(_HARNESS, "missing-sentinel-not-present", "replacement")


if __name__ == "__main__":
    unittest.main()
