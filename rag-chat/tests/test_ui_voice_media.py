"""Voice and voice-clone pages: a failed or empty transcription leaves no stale transcript to send,
live-synth WAV blob URLs are revoked when their list is cleared, and a live PCM stream that fails
midway is cancelled rather than left open.

Runs the pages' own code in node with stubbed DOM, fetch and Web Audio.
"""

import json
import shutil
import subprocess
import unittest
from unittest import mock

from app.routers import ui

_NODE = shutil.which("node")


def _page(name: str) -> str:
    with mock.patch.object(ui, "WHISPER_URL", "http://whisper"), mock.patch.object(ui, "TTS_URL", "http://tts"):
        return getattr(ui, name)().body.decode("utf-8")


def _run(script: str) -> dict:
    out = subprocess.run([_NODE, "-e", script], capture_output=True, text=True, check=True, timeout=30).stdout
    return json.loads(out)


# Minimal DOM, Web Audio and a scriptable PCM fetch shared by the live-synth scenarios.
_MEDIA_HARNESS = r"""
const listeners = new Map();
const el = () => ({ style: {}, textContent: "", innerHTML: "", value: "", disabled: false, children: [],
                    addEventListener(ev, fn) { listeners.set(this, fn); },
                    prepend(c) { this.children.unshift(c); }, appendChild(c) { this.children.push(c); } });
const document = { createElement: () => el(), getElementById: () => el() };
const created = [], revoked = [];
let blobN = 0;
const URL = { createObjectURL: () => { const u = "blob:" + (++blobN); created.push(u); return u; },
              revokeObjectURL: u => revoked.push(u) };
class Blob { constructor() {} }
class AC {
  constructor() { this.currentTime = 0; this.destination = {}; }
  resume() { return Promise.resolve(); }
  createBuffer(ch, n, sr) { return { duration: n / sr, copyToChannel() {} }; }
  createBufferSource() { return { connect() {}, start() {} }; }
  close() {}
}
const window = { AudioContext: AC };
const performance = { now: () => 0 };
function authHeaders(extra) { return Object.assign({}, extra || {}); }
function setTimeout() {}
let cancels = 0, failMidway = false;
function fetch() {
  const pcm = new Uint8Array(new Float32Array([0.1, 0.2]).buffer);
  let n = 0;
  return Promise.resolve({ ok: true, headers: { get: () => "24000" }, body: { getReader: () => ({
    read: () => {
      n++;
      if (n === 1) return Promise.resolve({ done: false, value: pcm });
      if (failMidway) return Promise.reject(new Error("network drop"));
      return Promise.resolve({ done: true });
    },
    cancel: () => { cancels++; return Promise.resolve(); },
  }) } });
}
const flush = async () => { for (let i = 0; i < 10; i++) await new Promise(r => setImmediate(r)); };
"""

_LIVE_SCENARIO = r"""
(async () => {
  const out = {};
  await listeners.get(LIVE_BTN)();              // a clean run makes one WAV blob
  await flush();
  out.afterFirst = { created: created.length, revoked: revoked.length, cancels };
  await listeners.get(LIVE_BTN)();              // the next run clears the list: the old blob goes
  await flush();
  out.afterSecond = { created: created.length, revoked: revoked.slice(), cancels };
  failMidway = true;
  await listeners.get(LIVE_BTN)();              // the stream drops midway: the reader is cancelled
  await flush();
  out.failed = { cancels, status: STATUS.textContent };
  process.stdout.write(JSON.stringify(out));
})();
"""

_LIVE_EXPECTED = {
    "afterFirst": {"created": 1, "revoked": 0, "cancels": 0},
    "afterSecond": {"created": 2, "revoked": ["blob:1"], "cancels": 0},
    "failed": {"cancels": 1, "status": "Error: network drop"},
}


@unittest.skipUnless(_NODE, "node not installed")
class VoicePageLiveSynthTests(unittest.TestCase):
    def test_blobs_revoked_on_clear_and_failed_stream_cancelled(self) -> None:
        page = _page("voice_ui")
        code = page[page.index("function downloadAs("):page.index("synthStreamBtn.addEventListener")]
        stubs = r"""
const audioList = el(), synthBtn = el(), synthLiveBtn = el(), ttsStatus = el();
function buildPayload() { return { text: "hi" }; }
const LIVE_BTN = synthLiveBtn, STATUS = ttsStatus;
"""
        self.assertEqual(_run(_MEDIA_HARNESS + stubs + code + _LIVE_SCENARIO), _LIVE_EXPECTED)


@unittest.skipUnless(_NODE, "node not installed")
class VoiceClonePageLiveTestTests(unittest.TestCase):
    def test_blobs_revoked_on_clear_and_failed_stream_cancelled(self) -> None:
        page = _page("voice_clone_ui")
        code = page[page.index("function testPayload()"):page.index("renderClips();\n      // Initial clone list")]
        stubs = r"""
const testAudio = el(), testBtn = el(), testLiveBtn = el(), testStatus = el();
function floatToWav() { return new Blob(); }
const LIVE_BTN = testLiveBtn, STATUS = testStatus;
"""
        payload = 'function testPayload() { return { text: "hi" }; }\n'  # declared last: overrides the page's
        self.assertEqual(_run(_MEDIA_HARNESS + stubs + code + payload + _LIVE_SCENARIO), _LIVE_EXPECTED)


_TRANSCRIBE_HARNESS = r"""
const el = () => ({ style: {}, textContent: "" });
const transcript = el(), sttMeta = el(), recLabel = el(), sendToChat = el(), sendToTts = el(), copyBtn = el();
let lastTranscript = "";
class FormData { append() {} }
const performance = { now: () => 0 };
function authHeaders(extra) { return Object.assign({}, extra || {}); }
let answer = null;
function fetch() { return answer(); }
const flush = async () => { for (let i = 0; i < 10; i++) await new Promise(r => setImmediate(r)); };
const visible = () => [sendToChat, sendToTts, copyBtn].filter(b => b.style.display !== "none").length;
"""

_TRANSCRIBE_SCENARIO = r"""
(async () => {
  const out = {};
  answer = () => Promise.resolve({ ok: true, json: () => Promise.resolve({ text: "old speech", duration: 1 }) });
  transcribeAudio(null); await flush();
  out.ok = { last: lastTranscript, visible: visible() };
  answer = () => Promise.resolve({ ok: false, status: 502 });
  transcribeAudio(null); await flush();
  out.error = { last: lastTranscript, visible: visible() };
  answer = () => Promise.resolve({ ok: true, json: () => Promise.resolve({ text: "old speech", duration: 1 }) });
  transcribeAudio(null); await flush();
  answer = () => Promise.resolve({ ok: true, json: () => Promise.resolve({ text: "", duration: 1 }) });
  transcribeAudio(null); await flush();
  out.empty = { last: lastTranscript, visible: visible() };
  process.stdout.write(JSON.stringify(out));
})();
"""


@unittest.skipUnless(_NODE, "node not installed")
class TranscribeStaleTranscriptTests(unittest.TestCase):
    def test_failed_or_empty_transcription_clears_the_previous_one(self) -> None:
        page = _page("voice_ui")
        fn = page[page.index("function transcribeAudio(blob)"):page.index("sendToChat.addEventListener")]
        self.assertEqual(_run(_TRANSCRIBE_HARNESS + fn + _TRANSCRIBE_SCENARIO), {
            "ok": {"last": "old speech", "visible": 3},
            "error": {"last": "", "visible": 0},
            "empty": {"last": "", "visible": 0},
        })


if __name__ == "__main__":
    unittest.main()
