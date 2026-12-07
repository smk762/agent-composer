"""Voice page: a slow speaker/clone response for an engine the user has already switched away from
must not fill the speaker list, and the "Cloned voices" group must never be added twice.

Runs the page's own loadVoices() in node against a minimal DOM and a fetch whose responses the test
resolves in a chosen order.
"""

import json
import shutil
import subprocess
import unittest
from unittest import mock

from app.routers import ui

_HARNESS = r"""
class El {
  constructor(tag) { this.tag = tag; this.children = []; this.parent = null; this.value = ""; this.textContent = ""; this.label = ""; this.selected = false; }
  set innerHTML(v) { this.children.forEach(c => c.parent = null); this.children = []; this._html = v; }
  get innerHTML() { return this._html || ""; }
  get firstChild() { return this.children[0] || null; }
  appendChild(c) { c.parent = this; this.children.push(c); return c; }
  insertBefore(c, ref) {
    c.parent = this;
    const i = ref ? this.children.indexOf(ref) : -1;
    if (i < 0) this.children.push(c); else this.children.splice(i, 0, c);
    return c;
  }
  remove() { if (this.parent) { this.parent.children = this.parent.children.filter(x => x !== this); this.parent = null; } }
  querySelectorAll(sel) {
    const m = /^optgroup\[label="(.*)"\]$/.exec(sel);
    return this.children.filter(c => c.tag === "optgroup" && (!m || c.label === m[1]));
  }
}
const document = { createElement: tag => new El(tag) };
const ttsSpeaker = new El("select");
const ttsEngine = new El("select");
const pending = {};
function authHeaders(extra) { return Object.assign({}, extra || {}); }
function fetch(url) {
  return new Promise(resolve => { pending[url] = body => resolve({ json: () => Promise.resolve(body) }); });
}
const flush = async () => { for (let i = 0; i < 20; i++) await new Promise(r => setImmediate(r)); };
"""

_SCENARIO = r"""
const snapshot = () => {
  const values = [];
  ttsSpeaker.children.forEach(c => {
    if (c.tag === "optgroup") c.children.forEach(o => values.push(o.value)); else values.push(c.value);
  });
  return { values, groups: ttsSpeaker.children.filter(c => c.tag === "optgroup").length };
};
const answer = async (url, body) => {
  if (pending[url]) { const f = pending[url]; delete pending[url]; f(body); }
  await flush();
};
(async () => {
  const out = {};
  // 1. Switch a -> b; b answers first, then a's stale responses land.
  loadVoices("a");
  loadVoices("b");
  await flush();
  await answer("/api/voice/speakers?engine=b", { speakers: ["b-spk"] });
  await answer("/api/voice/clones?engine=b", { clones: [{ voice_clone_id: "b1", name: "B" }] });
  await answer("/api/voice/speakers?engine=a", { speakers: ["a-spk"] });
  await answer("/api/voice/clones?engine=a", { clones: [{ voice_clone_id: "a1", name: "A" }] });
  out.stale = snapshot();
  // 2. Both speaker lists land before either clone list: still only b's voices, one clone group.
  loadVoices("a");
  loadVoices("b");
  await flush();
  await answer("/api/voice/speakers?engine=a", { speakers: ["a-spk"] });
  await answer("/api/voice/speakers?engine=b", { speakers: ["b-spk"] });
  await answer("/api/voice/clones?engine=a", { clones: [{ voice_clone_id: "a1", name: "A" }] });
  await answer("/api/voice/clones?engine=b", { clones: [{ voice_clone_id: "b1", name: "B" }] });
  out.interleaved = snapshot();
  process.stdout.write(JSON.stringify(out));
})();
"""


def _page() -> str:
    with mock.patch.object(ui, "WHISPER_URL", "http://whisper"), mock.patch.object(ui, "TTS_URL", "http://tts"):
        return ui.voice_ui().body.decode("utf-8")


class LoadVoicesRaceTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_stale_engine_responses_are_dropped(self) -> None:
        page = _page()
        start = page.index("function currentEngine()")
        end = page.index('fetch("/api/voice/engines")', start)
        script = _HARNESS + page[start:end] + _SCENARIO
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30).stdout
        res = json.loads(out)
        expected = {"values": ["clone:b1", "b-spk"], "groups": 1}
        self.assertEqual(res["stale"], expected)
        self.assertEqual(res["interleaved"], expected)

    def test_load_voices_uses_a_request_token(self) -> None:
        page = _page()
        fn = page[page.index("function loadVoices("):page.index('fetch("/api/voice/engines")')]
        self.assertIn("const token = ++voicesReq;", fn)
        self.assertIn("if (token !== voicesReq) return;", fn)


if __name__ == "__main__":
    unittest.main()
