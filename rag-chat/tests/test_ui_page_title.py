"""render_page() escapes the page title: it is text, not markup (pack-agent-composer-8fe106562a)."""

import unittest

from app.routers import ui


class PageTitleTests(unittest.TestCase):
    def test_markup_in_a_title_stays_text(self) -> None:
        page = ui.render_page("a & b</title><script>alert(1)</script>", "<p>body</p>").body.decode()
        self.assertIn("<title>a &amp; b&lt;/title&gt;&lt;script&gt;alert(1)&lt;/script&gt;</title>", page)
        self.assertNotIn("<script>alert(1)", page)
        self.assertIn("<p>body</p>", page)  # the body is trusted markup and stays as it is


if __name__ == "__main__":
    unittest.main()
