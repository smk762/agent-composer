"""CHANGELOG.md, scripts/release_notes.py and the release workflow agree. Stdlib only, no Docker."""

import contextlib
import importlib.util
import io
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("release_notes", REPO / "scripts" / "release_notes.py")
release_notes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release_notes)

SAMPLE = """# Changelog

## [Unreleased]

- next

## [0.10.0] - 2027-01-02

### Added

- ten

## [0.1.0] - 2026-11-14

- first

[Unreleased]: https://example.com/compare
"""


class SectionTests(unittest.TestCase):
    def test_a_section_ends_at_the_next_version_or_the_links(self) -> None:
        self.assertEqual(release_notes.section(SAMPLE, "0.10.0"), "### Added\n\n- ten")
        self.assertEqual(release_notes.section(SAMPLE, "0.1.0"), "- first")

    def test_a_missing_empty_or_partial_version_has_none(self) -> None:
        for version in ("0.1", "0.10", "1.0", "0.2.0", ""):
            self.assertEqual(release_notes.section(SAMPLE, version), "", version)
        self.assertEqual(release_notes.section("## [0.2.0]\n\n## [0.1.0]\n- x\n", "0.2.0"), "")

    def _main(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            return release_notes.main(list(argv)), out.getvalue()

    def test_the_command_takes_a_tag_and_fails_without_a_section(self) -> None:
        code, out = self._main("v0.1.0")
        self.assertEqual(code, 0)
        self.assertIn("first tagged version", out)
        self.assertEqual(self._main("v99.0.0"), (1, ""))


class ChangelogTests(unittest.TestCase):
    def test_unreleased_first_then_dated_versions_newest_first(self) -> None:
        heads = re.findall(r"(?m)^## (.*)$", (REPO / "CHANGELOG.md").read_text(encoding="utf-8"))
        self.assertEqual(heads[0], "[Unreleased]")
        versions = []
        for head in heads[1:]:
            match = re.fullmatch(r"\[(\d+)\.(\d+)\.(\d+)\] - \d{4}-\d{2}-\d{2}", head)
            self.assertIsNotNone(match, head)
            versions.append(tuple(map(int, match.groups())))
        self.assertEqual(versions, sorted(set(versions), reverse=True))


class ImageTests(unittest.TestCase):
    """A new service gets a published image, and compose names the image the workflow pushes."""

    def test_every_dockerfile_is_published_and_pulled_by_compose(self) -> None:
        services = sorted(p.parent.name for p in REPO.glob("*/Dockerfile"))
        workflow = (REPO / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        matrix = re.search(r"service: \[([^\]]+)\]", workflow).group(1)
        self.assertEqual(sorted(s.strip() for s in matrix.split(",")), services)

        compose = (REPO / "docker-compose.yml").read_text(encoding="utf-8")
        built = re.findall(r"context: \./([\w-]+)\n(?:      \S.*\n|    #.*\n)*?    image: (\S+)", compose)
        self.assertEqual(len(built), len(re.findall(r"(?m)^    build:", compose)), "a build: has no image:")
        self.assertEqual({context for context, _ in built}, set(services))
        for context, image in built:
            self.assertEqual(image, f"ghcr.io/smk762/agent-composer-{context}:${{AGENT_COMPOSER_TAG:-local}}")


if __name__ == "__main__":
    unittest.main()
