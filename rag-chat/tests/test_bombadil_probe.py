"""Unit tests for the Bombadil UI probe (tests/bombadil/probe.js).

Runs probe.js directly in Node against a lightweight DOM/window/fetch/MutationObserver stub:
- pack-agent-composer-dba781bf17: stale confirm() acceptance must not survive a non-destructive
  fetch (such as DELETE /api-keys/session or GET /models) or a subsequent confirm() refusal.
- pack-agent-composer-9baf786a04: every chat() call's MutationObserver must be disconnected when
  the chat reply finishes (or when error polling completes).
"""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

PROBE_JS = Path(__file__).resolve().parent / "bombadil" / "probe.js"
_NODE = shutil.which("node")


def _run_probe(scenario: str) -> dict:
    src = PROBE_JS.read_text(encoding="utf-8").replace("__SECRETS__", "[]")
    harness = f"""
const storage = new Map();
globalThis.sessionStorage = {{
  getItem: (k) => (storage.has(k) ? storage.get(k) : null),
  setItem: (k, v) => storage.set(k, String(v)),
}};
const statusEl = {{
  textContent: "",
  checkVisibility: () => true,
}};
const sendEl = {{ disabled: false }};
globalThis.document = {{
  currentScript: {{ remove() {{}} }},
  getElementById: (id) => (id === "status" ? statusEl : id === "send" ? sendEl : null),
}};
globalThis.location = {{ href: "http://127.0.0.1:9150/ui/chat" }};
let activeObservers = 0;
let createdObservers = 0;
let disconnectedObservers = 0;
const observerCallbacks = [];
globalThis.MutationObserver = class {{
  constructor(cb) {{
    this.cb = cb;
    this.active = false;
    createdObservers += 1;
  }}
  observe() {{
    if (!this.active) {{
      this.active = true;
      activeObservers += 1;
      observerCallbacks.push(this);
    }}
  }}
  disconnect() {{
    if (this.active) {{
      this.active = false;
      activeObservers -= 1;
      disconnectedObservers += 1;
    }}
  }}
}};
let fetchImpl = async () => new Response(JSON.stringify({{}}), {{ status: 200 }});
globalThis.window = globalThis;
globalThis.window.fetch = (...args) => fetchImpl(...args);

{src}

(async () => {{
{scenario}
}})().catch((err) => {{
  console.error(err);
  process.exit(1);
}});
"""
    proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise AssertionError(f"node failed ({proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return json.loads(proc.stdout.strip())


@unittest.skipUnless(_NODE, "node not installed")
class BombadilProbeTests(unittest.TestCase):
    def test_stale_confirm_acceptance_does_not_authorize_later_destructive_delete(self) -> None:
        result = _run_probe(
            """
            // 1. Accepted confirm() followed by a non-destructive DELETE /api-keys/session
            //    must NOT leave acceptance active for a later destructive DELETE.
            const first = window.confirm("log out?");
            if (!first) throw new Error("expected first confirm() to accept");
            await window.fetch("/api-keys/session", { method: "DELETE" });
            await window.fetch("/api-keys/key-123", { method: "DELETE" });

            // 2. Next confirm() refuses, next one accepts; a non-DELETE fetch clears it too.
            window.confirm("refused");
            const third = window.confirm("accepted");
            if (!third) throw new Error("expected third confirm() to accept");
            await window.fetch("/models", { method: "GET" });
            await window.fetch("/conversations/conv-1", { method: "DELETE" });

            // 3. Direct accepted confirm() immediately before a destructive DELETE is valid.
            window.confirm("refused");
            const fifth = window.confirm("delete key");
            if (!fifth) throw new Error("expected fifth confirm() to accept");
            await window.fetch("/api-keys/key-ok", { method: "DELETE" });

            console.log(JSON.stringify({ unconfirmed: window.__probe.unconfirmed }));
            """
        )
        self.assertEqual(result["unconfirmed"], ["/api-keys/key-123", "/conversations/conv-1"])

    def test_chat_mutation_observer_is_disconnected_after_reply(self) -> None:
        result = _run_probe(
            """
            fetchImpl = async () => {
              const enc = new TextEncoder();
              const stream = new ReadableStream({
                start(ctrl) {
                  ctrl.enqueue(enc.encode('data: {"content":"hi"}\\n\\ndata: [DONE]\\n\\n'));
                  ctrl.close();
                }
              });
              return new Response(stream, { status: 200 });
            };
            for (let i = 0; i < 3; i++) {
              const r = await window.fetch("/chat", { method: "POST" });
              await r.text();
            }
            // Also verify failed reply disconnects its observer once error polling completes.
            fetchImpl = async () => {
              statusEl.textContent = "Send failed: boom";
              return new Response("err", { status: 500 });
            };
            const errResp = await window.fetch("/chat", { method: "POST" });
            // Trigger mutation callbacks as the page updates #status.
            for (const obs of observerCallbacks) {
              if (obs.active) obs.cb();
            }
            await new Promise((r) => setTimeout(r, 60));

            console.log(JSON.stringify({
              createdObservers,
              disconnectedObservers,
              activeObservers,
              silentFailures: window.__probe.silentFailures,
              streaming: window.__probe.streaming,
              checking: window.__probe.checking,
            }));
            """
        )
        self.assertEqual(result["createdObservers"], 4)
        self.assertEqual(result["activeObservers"], 0)
        self.assertEqual(result["disconnectedObservers"], 4)
        self.assertEqual(result["silentFailures"], [])
        self.assertEqual(result["streaming"], 0)
        self.assertEqual(result["checking"], 0)


if __name__ == "__main__":
    unittest.main()
