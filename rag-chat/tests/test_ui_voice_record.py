"""Voice page: a second click on record while getUserMedia is still pending (e.g. during the mic
permission prompt) must not start a second recorder, which would overwrite the first and leave its
microphone live with no way to stop it.

Runs the page's own recording code in node with stubbed media APIs.
"""

import json
import shutil
import subprocess
import unittest
from unittest import mock

from app.routers import ui

_HARNESS = r"""
const listeners = {};
const el = () => ({ textContent: "", classList: { add() {}, remove() {} },
                    addEventListener(ev, fn) { listeners[ev] = fn; } });
const recBtn = el(), recLabel = el(), recTimer = el();
const streams = [], recorders = [], pendingMic = [];
let mediaRecorder = null, audioChunks = [], recStartTime = null, timerInterval = null;
let intervals = 0;
const liveIntervals = new Set();
function setInterval() { liveIntervals.add(++intervals); return intervals; }
function clearInterval(id) { liveIntervals.delete(id); }
class MediaRecorder {
  constructor(stream) { this.stream = stream; this.state = "inactive"; this.mimeType = "audio/webm"; recorders.push(this); }
  start() { this.state = "recording"; }
  stop() { this.state = "inactive"; if (this.onstop) this.onstop(); }
}
MediaRecorder.isTypeSupported = () => true;
const window = { MediaRecorder };
function makeStream() {
  const track = { live: true, stop() { this.live = false; } };
  const s = { track, getTracks: () => [track] };
  streams.push(s);
  return s;
}
const navigator = { mediaDevices: {
  getUserMedia: () => new Promise(resolve => pendingMic.push(() => resolve(makeStream()))),
} };
function transcribeAudio() {}
const flush = async () => { for (let i = 0; i < 10; i++) await new Promise(r => setImmediate(r)); };
"""

_SCENARIO = r"""
(async () => {
  // Two clicks before the permission prompt is answered, then the prompt resolves.
  listeners.click();
  listeners.click();
  pendingMic.forEach(f => f());
  await flush();
  // Click to stop: every microphone that was opened must be released.
  listeners.click();
  await flush();
  process.stdout.write(JSON.stringify({
    recorders: recorders.length,
    intervals,
    activeIntervals: liveIntervals.size,   // every timer started was cleared on stop
    liveTracks: streams.filter(s => s.track.live).length,
  }));
})();
"""


def _page() -> str:
    with mock.patch.object(ui, "WHISPER_URL", "http://whisper"), mock.patch.object(ui, "TTS_URL", "http://tts"):
        return ui.voice_ui().body.decode("utf-8")


class RecordDoubleClickTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_double_click_before_mic_resolves_leaves_no_live_mic(self) -> None:
        page = _page()
        start = page.index("// ── Recording ──")
        end = page.index("function transcribeAudio(", start)
        script = _HARNESS + page[start:end] + _SCENARIO
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertEqual(json.loads(out), {"recorders": 1, "intervals": 1, "activeIntervals": 0, "liveTracks": 0})

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_setup_failure_after_the_mic_is_granted_releases_it(self) -> None:
        # pack-agent-composer-3de8590658: start() throwing left the tracks live under "Mic access denied".
        page = _page()
        start = page.index("// ── Recording ──")
        end = page.index("function transcribeAudio(", start)
        scenario = r"""
(async () => {
  MediaRecorder.prototype.start = function () { throw new Error("recorder busy"); };
  listeners.click();
  pendingMic.forEach(f => f());
  await flush();
  process.stdout.write(JSON.stringify({
    liveTracks: streams.filter(s => s.track.live).length,
    activeIntervals: liveIntervals.size,
    label: recLabel.textContent,
  }));
})();
"""
        out = subprocess.run(["node", "-e", _HARNESS + page[start:end] + scenario],
                             capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertEqual(json.loads(out), {"liveTracks": 0, "activeIntervals": 0,
                                           "label": "Recording failed: recorder busy"})

    def test_start_is_guarded_while_mic_is_pending(self) -> None:
        page = _page()
        fn = page[page.index("function startRecording()"):page.index("function stopRecording()")]
        self.assertLess(fn.index("if (recStarting) return;"), fn.index("getUserMedia"))
        catch = fn[fn.index("}).catch(err => {"):]
        self.assertIn("recStarting = false;", catch)


if __name__ == "__main__":
    unittest.main()
