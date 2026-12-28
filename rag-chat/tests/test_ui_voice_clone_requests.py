"""Voice-clone page: a failed clone listing is reported as a failure, not as "no saved voices", and an overwrite
retry goes to the engine that answered 409, whatever the dropdown says by then.

Runs the page's own loadClones() and create handler in node against stubbed DOM and fetch.
"""

import json
import shutil
import subprocess
import unittest
from unittest import mock

from app.routers import ui

_HARNESS = r"""
const el = () => ({ innerHTML: "", textContent: "", value: "", disabled: false, appendChild() {} });
const document = { createElement: el };
const vcEngine = el(), cloneList = el(), testClone = el(), testStatus = el(), testText = el();
const createBtn = el(), createStatus = el(), voiceName = el(), refText = el();
let onCreate = null;
createBtn.addEventListener = (_, f) => { onCreate = f; };
function authHeaders() { return {}; }
function esc(s) { return String(s); }
function renderReport() {}
class FormData { append() {} }
"""


def _page() -> str:
    with mock.patch.object(ui, "WHISPER_URL", "http://whisper"), mock.patch.object(ui, "TTS_URL", "http://tts"):
        return ui.voice_clone_ui().body.decode("utf-8")


def _between(src: str, start: str, end: str) -> str:
    i = src.index(start)
    return src[i:src.index(end, i)]


def _node(script: str) -> dict:
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30).stdout
    return json.loads(out)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class VoiceCloneRequestTests(unittest.TestCase):
    def setUp(self) -> None:
        page = _page()
        self.engine_js = _between(page, "function currentEngine()", "const ENGINE_HINTS")
        self.load_js = _between(page, "let clonesSeq = 0;", "// ── Import a voice archive")
        self.create_js = _between(page, "// ── Create clone", "// ── Saved clones")

    def test_a_failed_listing_is_not_shown_as_empty(self) -> None:
        res = _node(_HARNESS + self.engine_js + self.load_js + r"""
(async () => {
  const out = {};
  for (const status of [401, 503, 200]) {
    testClone.innerHTML = "<option>from the last engine</option>";
    global.fetch = async () => ({ status, ok: status < 300,
      json: async () => status < 300 ? { clones: [] } : { detail: "nope" } });
    await loadClones();
    out[status] = { list: cloneList.innerHTML, tester: testClone.innerHTML };
  }
  process.stdout.write(JSON.stringify(out));
})();
""")
        for status, reason in (("401", "/ui/api-keys"), ("503", "HTTP 503")):
            self.assertIn("Failed to load voices", res[status]["list"])
            self.assertIn(reason, res[status]["list"])
            self.assertNotIn("from the last engine", res[status]["tester"])
        self.assertIn("No saved voices yet", res["200"]["list"])

    def test_the_overwrite_retry_goes_to_the_engine_that_reported_the_conflict(self) -> None:
        res = _node(_HARNESS + self.engine_js + r"""
let clips = [{ blob: "b", name: "a.wav", seconds: 10 }];
const loaded = [], urls = [];
async function loadClones(id) { loaded.push(id === undefined ? null : id); }
function confirm() { return true; }
""" + self.create_js + r"""
(async () => {
  vcEngine.value = "xtts";
  voiceName.value = "Ann";
  global.fetch = async url => {
    urls.push(url);
    vcEngine.value = "miso";   // the user switches engine while the first request is in flight
    return urls.length === 1 ? { status: 409, ok: false }
      : { status: 200, ok: true, json: async () => ({ voice_clone_id: "x1", name: "Ann" }) };
  };
  await onCreate();
  process.stdout.write(JSON.stringify({ urls, loaded }));
})();
""")
        self.assertEqual(res["urls"], ["/api/voice/clone?engine=xtts"] * 2)
        self.assertEqual(res["loaded"], [None])  # xtts's new id isn't selected in miso's list


if __name__ == "__main__":
    unittest.main()
