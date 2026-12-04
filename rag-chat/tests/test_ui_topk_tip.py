"""Pipeline Lab run dialog: the Top-K help tooltip must still work in "Run all" mode, where more
stage rows are appended with ``innerHTML +=`` after the Top-K row (each append re-creates every
child node, dropping listeners bound before it).

Runs the page's own openRunModal() and bindTip() in node against a DOM stub whose innerHTML
writes replace the container's nodes.
"""

import json
import shutil
import subprocess
import unittest

from app.routers import ui

_HARNESS = r"""
// Every innerHTML write re-creates the container's children: listeners on old nodes are lost.
let generation = 0;
const nodes = {};
const body = {
  _html: "",
  get innerHTML() { return this._html; },
  set innerHTML(v) { this._html = v; generation++; },
};
const fixed = { cfgBody: body, cfgTitle: { textContent: "" }, cfgModal: { style: {} } };
const document = { getElementById: id => {
  if (fixed[id]) return fixed[id];
  if (!body._html.includes('id="' + id + '"')) return null;
  const key = id + "@" + generation;
  return nodes[key] = nodes[key] || { id, listeners: {}, addEventListener(ev, fn) { this.listeners[ev] = fn; } };
} };
const _tipEl = { textContent: "", style: {} };
let _stageCfg = {};
let _ollamaModels = ["m1"];
const DEFAULT_MODEL = "m0";
async function fetchModels() {}
"""

_SCENARIO = r"""
(async () => {
  const out = {};
  for (const target of [1, "all"]) {
    await openRunModal(target);
    const tip = document.getElementById("tipTopK");
    tip.listeners.mouseenter && tip.listeners.mouseenter();
    out[target] = { bound: !!tip.listeners.mouseenter, shown: _tipEl.style.display === "block" };
    _tipEl.style.display = "none";
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


class TopKTooltipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.page = ui.pipeline_ui().body.decode("utf-8")

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_tooltip_survives_run_all(self) -> None:
        bind = self.page[self.page.index("function bindTip("):self.page.index('bindTip("tipLabels"')]
        modal = self.page[self.page.index("async function openRunModal("):self.page.index("function closeCfg()")]
        script = ui.ESC_JS + _HARNESS + bind + modal + _SCENARIO
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertEqual(json.loads(out), {"1": {"bound": True, "shown": True}, "all": {"bound": True, "shown": True}})

    def test_bind_follows_the_last_innerhtml_append(self) -> None:
        modal = self.page[self.page.index("async function openRunModal("):self.page.index("function closeCfg()")]
        self.assertGreater(modal.index('bindTip("tipTopK"'), modal.rindex("body.innerHTML +="))


if __name__ == "__main__":
    unittest.main()
