"""Voice page, chunked synthesis: a last SSE event without a trailing newline still plays
(pack-agent-composer-2e13942cab). Runs the page's own stream handler in node with a stubbed fetch."""

import json
import shutil
import subprocess
import unittest
from unittest import mock

from app.routers import ui

_HARNESS = r"""
let handler = null;
const synthStreamBtn = { disabled: false, addEventListener(ev, fn) { handler = fn; } };
const ttsStatus = { textContent: "" };
const added = [];
function buildPayload() { return { text: "Hello. World." }; }
function clearAudioList() {}
function authHeaders(h) { return h; }
function addAudioItem(url, text, index) { added.push(index); return { play: () => Promise.resolve() }; }
const enc = new TextEncoder();
// Two events; the second has no trailing newline, and its bytes arrive split mid-character.
const wire = enc.encode('data: {"chunk_index":0,"audio_url":"/a0","text":"Hello."}\n\n' +
                        'data: {"chunk_index":1,"audio_url":"/a1","text":"Wörld."}');
const cut = wire.length - 10;
const parts = [wire.slice(0, cut), wire.slice(cut)];
function fetch() {
  return Promise.resolve({ ok: true, body: { getReader: () => ({
    read: () => Promise.resolve(parts.length ? { done: false, value: parts.shift() } : { done: true }),
  }) } });
}
const flush = async () => { for (let i = 0; i < 20; i++) await new Promise(r => setImmediate(r)); };
"""

_SCENARIO = r"""
(async () => {
  handler();
  await flush();
  process.stdout.write(JSON.stringify({ added, status: ttsStatus.textContent, disabled: synthStreamBtn.disabled }));
})();
"""


def _page() -> str:
    with mock.patch.object(ui, "WHISPER_URL", "http://whisper"), mock.patch.object(ui, "TTS_URL", "http://tts"):
        return ui.voice_ui().body.decode("utf-8")


class SynthStreamTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_last_event_without_a_trailing_newline_is_played(self) -> None:
        page = _page()
        start = page.index('synthStreamBtn.addEventListener("click"')
        end = page.index("\n    })();", start)
        out = subprocess.run(["node", "-e", _HARNESS + page[start:end] + _SCENARIO],
                             capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertEqual(json.loads(out), {"added": [0, 1], "status": "Streaming complete", "disabled": False})


if __name__ == "__main__":
    unittest.main()
