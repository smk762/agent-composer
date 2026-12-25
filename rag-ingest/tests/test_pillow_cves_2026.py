"""fastembed pulls in Pillow, whose releases before 13.0.0 carry CVE-2026-112390 and CVE-2026-96638.

rag-ingest decodes no images, but the image must not ship the vulnerable release (pack-agent-composer-a64d837bd7).
"""

import unittest
from importlib.metadata import requires, version


def _release(v: str) -> tuple[int, ...]:
    return tuple(int(part) for part in v.split(".")[:3])


class PillowTests(unittest.TestCase):
    def test_the_installed_pillow_has_the_fixes(self) -> None:
        self.assertGreaterEqual(_release(version("pillow")), (13, 0, 0))

    def test_it_is_still_fastembed_that_needs_it(self) -> None:
        # When fastembed drops Pillow, drop the pin in requirements.txt too.
        self.assertTrue(any(r.lower().startswith("pillow") for r in requires("fastembed") or []))


if __name__ == "__main__":
    unittest.main()
