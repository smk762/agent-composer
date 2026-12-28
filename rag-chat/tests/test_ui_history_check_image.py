"""Generate page, History tab: "Check image" compares an image with the prompt that produced it, so
/api/generations returns each generation's prompt, the History tab passes it to renderMedia, and an
image with no prompt gets no "Check image" button (never a guard check with an empty input).

The API part runs against in-memory SQLite; renderMedia runs in node against a minimal DOM.
"""

import json
import shutil
import subprocess
import unittest

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.models.orm import Generation
from app.models.schemas import AuthContext
from app.routers import media, ui

AUTH = AuthContext(user_id="u1", via="dev")


def _function_body(page: str, signature: str) -> str:
    """The source of the function declared by ``signature``, up to its matching closing brace."""
    start = page.index(signature)
    depth, j = 0, page.index("{", start)
    while True:
        depth += {"{": 1, "}": -1}.get(page[j], 0)
        j += 1
        if depth == 0:
            return page[start:j]


class ListGenerationsPromptTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        async with self.engine.begin() as conn:
            await conn.run_sync(Generation.__table__.create)
            await conn.run_sync(media.MediaAsset.__table__.create)
        self.Session = sessionmaker(self.engine, class_=AsyncSession, expire_on_commit=False)

    async def asyncTearDown(self) -> None:
        await self.engine.dispose()

    async def test_each_generation_carries_its_prompt(self) -> None:
        rows = {
            "with": json.dumps({"prompt": "a red fox", "provider": "p"}),
            "without": json.dumps({"provider": "p"}),
            "broken": "{not json",
            "none": None,
        }
        async with self.Session() as db:
            for gid, params in rows.items():
                db.add(Generation(id=gid, user_id="u1", provider_name="p", capability="image",
                                  status="completed", request_params_json=params))
            await db.commit()
            out = await media.list_generations(auth=AUTH, db=db)
        self.assertEqual({g.id: g.prompt for g in out},
                         {"with": "a red fox", "without": None, "broken": None, "none": None})


_HARNESS = r"""
class El {
  constructor(tag) { this.tag = tag; this.children = []; this.style = {}; }
  append(...c) { this.children.push(...c); }
  appendChild(c) { this.children.push(c); return c; }
  setAttribute() {}
  addEventListener(type, fn) { (this.on = this.on || {})[type] = fn; }
  classList = { remove: c => { this[c] = false; }, toggle: c => { this[c] = !this[c]; } };
  showModal() { this.open = true; }
  close() { this.open = false; }
}
const galleries = {};
const document = { createElement: t => new El(t), getElementById: id => (galleries[id] = galleries[id] || new El("div")) };
const opened = [];
const window = { location: { href: "http://host:9150/ui/generate" }, open: url => opened.push(url) };
"""

_SCENARIO = r"""
renderMedia("g1", [{ url: "/api/media/1", media_type: "image", filename: "a.png" }], "a red fox");
renderMedia("g2", [{ url: "/api/media/2", media_type: "image", filename: "b.png" }]);
const buttons = id => galleries[id].children[0].children.filter(c => c.tag === "button").length;
process.stdout.write(JSON.stringify({ withPrompt: buttons("g1"), withoutPrompt: buttons("g2"),
                                      items: galleries["g2"].children.length }));
"""


class RenderMediaPromptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.page = ui.generate_ui().body.decode("utf-8")

    def test_history_passes_the_stored_prompt(self) -> None:
        hist = _function_body(self.page, "async function loadHistory()")
        self.assertIn('const gallery = document.getElementById("hist-gallery")', hist)
        self.assertIn('renderMedia("hist-gallery", g.media, g.prompt)', hist)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_no_check_button_without_a_prompt(self) -> None:
        # The served page is already rendered: its JS has single braces, so it runs as is.
        fns = self.page[self.page.index("const viewer ="):self.page.index("async function checkOutputImage")]
        script = _HARNESS + fns + _SCENARIO
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertEqual(json.loads(out), {"withPrompt": 1, "withoutPrompt": 0, "items": 1})

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_a_click_shows_the_image_full_size_in_the_page(self) -> None:
        # A media URL answers as an attachment, so opening it in a tab only downloads the file.
        fns = self.page[self.page.index("const viewer ="):self.page.index("async function checkOutputImage")]
        scenario = r"""
renderMedia("g", [{ url: "/api/media/1", media_type: "image", filename: "a.png" },
                  { url: "/api/media/2", media_type: "video", filename: "b.mp4" }]);
const [image, video] = galleries.g.children, out = {};
for (const el of [video, video.children[0]]) if (el.on && el.on.click) el.on.click({ target: el });
out.afterVideo = !!viewer.open;  // its own controls play it: a click must open or download nothing
image.children[0].on.click({});
out.shown = [viewer.open, galleries["viewer-img"].src, galleries["viewer-download"].download];
galleries["viewer-img"].on.click({});
out.actual = viewer.actual;
viewer.on.click({ target: galleries["viewer-img"] });
out.stillOpen = viewer.open;
viewer.on.click({ target: viewer });
out.closed = !viewer.open;
out.tabs = opened;
process.stdout.write(JSON.stringify(out));
"""
        out = subprocess.run(["node", "-e", _HARNESS + fns + scenario],
                             capture_output=True, text=True, check=True, timeout=30).stdout
        self.assertEqual(json.loads(out), {
            "afterVideo": False, "shown": [True, "http://host:9150/api/media/1", "a.png"],
            "actual": True, "stillOpen": True, "closed": True, "tabs": []})


if __name__ == "__main__":
    unittest.main()
