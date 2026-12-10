"""Chat page: a send that fails (HTTP error, unreachable server, empty stream, an error part-way
through the stream, or a stream that closes before [DONE]) must not stay in the transcript, or the next request carries an unanswered user
turn (or a cut-off reply) ahead of the new message. The text goes back to the box to resend.

Runs the page's own send() in node with stubbed DOM and fetch.
"""

import json
import shutil
import subprocess
import unittest

from app.routers import ui

_HARNESS = r"""
console.debug = console.warn = console.error = () => {};   // stdout carries only the result
const el = () => ({ style: {}, textContent: "", value: "", disabled: false, scrollTop: 0, scrollHeight: 0,
                    appendChild() {}, focus() {} });
const document = { createElement: el };
const msgEl = el(), statusEl = el(), logEl = el(), waitTextEl = el();
let history = [], sending = false, currentConversationId = null, waitStart = Date.now();
function currentModel() { return ""; }
function setSending(on) { sending = on; }
function renderHistory() {}
function authHeaders() { return {}; }
const stream = lines => {
  const queue = [new TextEncoder().encode(lines.map(l => "data: " + l + "\n\n").join(""))];
  return { ok: true, body: { getReader: () => ({
    read: () => Promise.resolve(queue.length ? { done: false, value: queue.shift() } : { done: true }),
  }) } };
};
const delta = text => JSON.stringify({ choices: [{ delta: { content: text } }] });
const failures = {
  http_error: () => Promise.resolve({ ok: false, status: 500, text: () => Promise.resolve("boom") }),
  unreachable: () => Promise.reject(new Error("network down")),
  empty_stream: () => Promise.resolve(stream(["[DONE]"])),
  error_mid_stream: () => Promise.resolve(stream([delta("Hel"), JSON.stringify({ error: "model crashed" }), "[DONE]"])),
  // The connection closed cleanly before [DONE] (a proxy cut it): the partial reply is not an answer.
  cut_short: () => Promise.resolve(stream([delta("Hel")])),
};
let respond = null;
const requests = [];
function fetch(url, opts) {
  requests.push(JSON.parse(opts.body).messages);
  return respond();
}
"""

_SCENARIO = r"""
(async () => {
  const out = {};
  for (const name of Object.keys(failures)) {
    history = [{ role: "user", content: "earlier" }, { role: "assistant", content: "reply" }];
    requests.length = 0;
    msgEl.value = "first";
    respond = failures[name];
    await send();
    const afterFailure = { transcript: history.map(m => m.content), box: msgEl.value, sending };
    msgEl.value = "second";
    respond = () => Promise.resolve(stream([delta("ok"), "[DONE]"]));
    await send();
    out[name] = {
      afterFailure,
      nextRequest: requests[1].map(m => m.role + ":" + m.content),
      transcript: history.map(m => m.role + ":" + m.content),
    };
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


class FailedSendTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_failed_send_leaves_no_turn_in_the_transcript(self) -> None:
        page = ui.chat_ui().body.decode("utf-8")
        send = page[page.index("async function send()"):page.index('sendBtn.addEventListener("click", send)')]
        script = _HARNESS + send + _SCENARIO
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30).stdout
        expected = {
            "afterFailure": {"transcript": ["earlier", "reply"], "box": "first", "sending": False},
            "nextRequest": ["user:earlier", "assistant:reply", "user:second"],
            "transcript": ["user:earlier", "assistant:reply", "user:second", "assistant:ok"],
        }
        self.assertEqual(json.loads(out), {
            "http_error": expected,
            "unreachable": expected,
            "empty_stream": expected,
            "error_mid_stream": expected,
            "cut_short": expected,
        })

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_answered_send_joins_the_transcript(self) -> None:
        page = ui.chat_ui().body.decode("utf-8")
        send = page[page.index("async function send()"):page.index('sendBtn.addEventListener("click", send)')]
        scenario = r"""
        (async () => {
          msgEl.value = "hello";
          respond = () => Promise.resolve(stream([delta("hi "), delta("there"), "[DONE]"]));
          await send();
          process.stdout.write(JSON.stringify({ transcript: history.map(m => m.role + ":" + m.content), box: msgEl.value }));
        })();
        """
        out = subprocess.run(["node", "-e", _HARNESS + send + scenario], capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertEqual(json.loads(out), {"transcript": ["user:hello", "assistant:hi there"], "box": ""})


if __name__ == "__main__":
    unittest.main()
