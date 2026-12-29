"""CHANGELOG.md, scripts/release_notes.py and the release workflow agree. Stdlib only, no Docker."""

import contextlib
import importlib.util
import io
import os
import re
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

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

    def test_wrapped_lines_are_joined_but_blocks_are_kept(self) -> None:
        for wrapped, joined in (
            ("### Added\n\n- one\n  two\n  - inner\n    more\n- three", "### Added\n\n- one two\n  - inner more\n- three"),
            ("A line\nand its rest.\n\nNext", "A line and its rest.\n\nNext"),
            ("```\na\nb\n```\nafter\nit", "```\na\nb\n```\nafter it"),
        ):
            with self.subTest(wrapped=wrapped):
                self.assertEqual(release_notes.unwrap(wrapped), joined)

    def test_tilde_and_nested_fences_are_protected_from_line_joining(self) -> None:
        for wrapped, expected in (
            ("~~~python\na = 1\nb = 2\n\nc = 3\n~~~\nafter\nit", "~~~python\na = 1\nb = 2\n\nc = 3\n~~~\nafter it"),
            ("````md\n```\nkeep\nseparate\n```\n````\njoin\nme", "````md\n```\nkeep\nseparate\n```\n````\njoin me"),
            ("~~~~\n~~~\nstill\nfenced\n~~~~\nout\nhere", "~~~~\n~~~\nstill\nfenced\n~~~~\nout here"),
            ("```\n~~~\nnot closed\n```\nafter\nwrap", "```\n~~~\nnot closed\n```\nafter wrap"),
        ):
            with self.subTest(wrapped=wrapped):
                self.assertEqual(release_notes.unwrap(wrapped), expected)

    def test_indented_code_keeps_its_lines(self) -> None:
        # pack-agent-composer-e0851d67da: only fences at the margin counted as code, so these were joined into one line.
        for kept in (
            "Run:\n\n    a = 1\n    b = 2\n\n    c = 3\n\nafter",
            "### Upgrade\n    a\n    b",
            "- item:\n\n      a\n      b\n- next",
            "1. item:\n\n    ```\n    a\n    b\n    ```\n2. next",
            "- outer\n  - inner:\n    ```sh\n    a\n    b\n    ```\n- next",
            "- ```\n  a\n  b\n  ```\n- next",
            "Run:\n\n\ta = 1\n\tb = 2\n\nafter",
            "Run:\n\n  \ta\n  \tb",
            "- item:\n\n\t\ta\n\t\tb\n- next",
        ):
            with self.subTest(kept=kept):
                self.assertEqual(release_notes.unwrap(kept), kept)

    def test_indented_text_that_is_not_code_is_still_joined(self) -> None:
        for wrapped, joined in (
            ("A line\n    and its rest", "A line and its rest"),
            ("A line\n\tand its rest", "A line and its rest"),
            ("- one\n\n\tsecond paragraph\n\tgoes on", "- one\n\n\tsecond paragraph goes on"),
            ("- one\n\n  second paragraph\n  goes on", "- one\n\n  second paragraph goes on"),
            ("- one\n  - two\n\n    second paragraph\n    goes on", "- one\n  - two\n\n    second paragraph goes on"),
            ("- ```\n  a\n  ```\n  after\n  it", "- ```\n  a\n  ```\n  after it"),
        ):
            with self.subTest(wrapped=wrapped):
                self.assertEqual(release_notes.unwrap(wrapped), joined)

    def test_explicit_hard_line_breaks_are_preserved(self) -> None:
        for wrapped, expected in (
            ("Line one  \nLine two\nand three", "Line one  \nLine two and three"),
            ("Line one\\\nLine two\nand three", "Line one\\\nLine two and three"),
            ("Escaped backslash \\\\\njoins normally", "Escaped backslash \\\\ joins normally"),
        ):
            with self.subTest(wrapped=wrapped):
                self.assertEqual(release_notes.unwrap(wrapped), expected)

    def test_rules_and_heading_underlines_keep_their_own_line(self) -> None:
        # pack-agent-composer-3f8f753248: "Title\n---" became the paragraph "Title ---".
        for wrapped, expected in (
            ("Title\n---\nbody\nmore", "Title\n---\nbody more"),
            ("Title\n===\nbody", "Title\n===\nbody"),
            ("Title\n  -----  \nbody", "Title\n  -----  \nbody"),
            ("text\n***\nafter\nit", "text\n***\nafter it"),
            ("a wrapped\n--flag stays", "a wrapped --flag stays"),
        ):
            with self.subTest(wrapped=wrapped):
                self.assertEqual(release_notes.unwrap(wrapped), expected)

    def test_unpadded_tables_and_paren_ordered_lists_start_their_own_blocks(self) -> None:
        # pack-agent-composer-071dc26ebe: unpadded table rows (|a|b|) and "1)" list markers were joined into the paragraph above.
        for wrapped, expected in (
            ("Summary\n|a|b|\n|---|---|\n|1|2|", "Summary\n|a|b|\n|---|---|\n|1|2|"),
            ("Intro\n1) first\n   more\n2) second", "Intro\n1) first more\n2) second"),
            ("Intro\n  |col1|col2|", "Intro\n  |col1|col2|"),
        ):
            with self.subTest(wrapped=wrapped):
                self.assertEqual(release_notes.unwrap(wrapped), expected)

    def _main(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            return release_notes.main(list(argv)), out.getvalue()

    def test_the_command_takes_a_tag_and_fails_without_a_section(self) -> None:
        code, out = self._main("v0.1.0")
        self.assertEqual(code, 0)
        self.assertIn("first tagged version", out)
        self.assertEqual(self._main("v99.0.0"), (1, ""))

    def test_a_tag_the_images_cannot_carry_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            changelog = Path(tmp) / "CHANGELOG.md"
            changelog.write_text("## [0.2.0rc1]\n- x\n## [0.2]\n- x\n## [0.2.0-rc1]\n- candidate\n", encoding="utf-8")
            with mock.patch.object(release_notes, "CHANGELOG", changelog):
                self.assertEqual(self._main("v0.2.0rc1"), (1, ""))
                self.assertEqual(self._main("v0.2"), (1, ""))
                self.assertEqual(self._main("v0.2.0-rc1"), (0, "- candidate\n"))


class ChangelogTests(unittest.TestCase):
    def test_unreleased_first_then_dated_versions_newest_first(self) -> None:
        heads = re.findall(r"(?m)^## (.*)$", (REPO / "CHANGELOG.md").read_text(encoding="utf-8"))
        self.assertEqual(heads[0], "[Unreleased]")
        versions = []
        for head in heads[1:]:
            match = re.fullmatch(r"\[(\d+)\.(\d+)\.(\d+)(?:-rc(\d+))?\] - \d{4}-\d{2}-\d{2}", head)
            self.assertIsNotNone(match, head)
            *final, candidate = match.groups()
            # A candidate comes before its final version.
            versions.append((*map(int, final), float("inf") if candidate is None else int(candidate)))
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

    def test_latest_moves_only_after_every_image_and_for_the_newest_final_tag(self) -> None:
        workflow = (REPO / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        jobs = dict(re.findall(r"(?ms)^  ([\w-]+):\n(.*?)(?=^  [\w-]+:\n|\Z)", workflow.split("\njobs:\n")[1]))
        self.assertIn("tags: type=semver,pattern={{version}}\n", jobs["image"])
        self.assertIn("needs: image\n", jobs["latest"])
        self.assertIn("needs: latest\n", jobs["github-release"])
        script = textwrap.dedent(jobs["latest"].split("run: |\n")[1])
        tags = ("v0.2.0", "v0.10.0", "v0.10.0^{}", "v0.9.1", "v0.11.0-rc1")
        fakes = ("git() { printf 'abc\\trefs/tags/%s\\n' " + " ".join(f"'{t}'" for t in tags) + "; }\n"
                 "docker() { echo \"$*\"; }\n")
        for tag, moves in (("v0.10.0", True), ("v0.9.1", False), ("v0.11.0-rc1", False)):
            with self.subTest(tag=tag):
                out = subprocess.run(["bash", "-e", "-c", fakes + script], cwd=REPO, text=True, check=True,
                                     capture_output=True, env={**os.environ, "GITHUB_REF_NAME": tag, "OWNER": "o"}).stdout
                pushed = re.findall(r"--tag ghcr\.io/o/agent-composer-([\w-]+):latest \S+:0\.10\.0$", out, re.M)
                expected = sorted(p.parent.name for p in REPO.glob("*/Dockerfile")) if moves else []
                self.assertEqual(sorted(pushed), expected)
                self.assertEqual("imagetools" in out, moves)


class HeadingUnwrapTests(unittest.TestCase):
    def test_an_indented_or_bare_heading_is_not_joined_to_the_next_line(self) -> None:
        for heading in ("  ## Heading", "   # Heading", "#", "###"):
            with self.subTest(heading=heading):
                self.assertEqual(release_notes.unwrap(f"{heading}\ntext"), f"{heading}\ntext")

if __name__ == "__main__":
    unittest.main()
