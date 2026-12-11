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


if __name__ == "__main__":
    unittest.main()
