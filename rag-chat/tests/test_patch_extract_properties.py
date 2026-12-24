"""Property tests for ``extract_patch`` (#145), which pulls a unified diff out of a model's free-form reply.

The example tests pin a few replies; these generate diffs (git and plain headers, several files and hunks,
renames, binary notes, any text on a line) and the prose around them, and check the diff comes back as it
went in. The one change ``extract_patch`` is documented to make is ``\\r\\n`` -> ``\\n``.
"""

import unittest

import conftest  # noqa: F401  hypothesis profiles (unittest does not load conftest.py itself)
from hypothesis import example, given
from hypothesis import strategies as st

from app.repair.patch_applier import extract_patch

# Any character a source line can hold, lone surrogates and the separators str.splitlines() breaks on included.
line_text = st.text(st.characters(exclude_characters="\n", exclude_categories=[]), max_size=30)
any_text = st.text(st.characters(exclude_categories=[]), max_size=300)
paths = st.lists(st.sampled_from(["a", "src", "x.py", "my file.txt", "dir-1", "Makefile"]), min_size=1, max_size=3).map(
    "/".join
)
counts = st.integers(min_value=0, max_value=400)


@st.composite
def hunks(draw) -> list[str]:
    old, new = (draw(st.one_of(counts.map(str), st.tuples(counts, counts).map(lambda p: f"{p[0]},{p[1]}")))
                for _ in range(2))
    section = draw(st.one_of(st.just(""), line_text.map(lambda t: " " + t)))
    lines = [f"@@ -{old} +{new} @@{section}"]
    lines += [kind + text for kind, text in draw(st.lists(st.tuples(st.sampled_from(" +-"), line_text),
                                                          min_size=1, max_size=8))]
    if draw(st.booleans()):
        lines.append("\\ No newline at end of file")
    return lines


@st.composite
def file_diffs(draw, git: bool) -> list[str]:
    path = draw(paths)
    lines: list[str] = []
    kind = draw(st.sampled_from(["edit", "new", "deleted", "rename", "binary", "mode"])) if git else "edit"
    if git:
        lines.append(f"diff --git a/{path} b/{path}")
    if kind == "rename":
        other = draw(paths)
        lines += ["similarity index 100%", f"rename from {path}", f"rename to {other}"]
        return lines
    if kind == "mode":
        return lines + ["old mode 100644", "new mode 100755"]
    if kind == "binary":
        return lines + ["index 1a2b3c4..5d6e7f8 100644", f"Binary files a/{path} and b/{path} differ"]
    if kind == "new":
        lines += ["new file mode 100644", "index 0000000..5d6e7f8"]
    elif kind == "deleted":
        lines += ["deleted file mode 100644", "index 1a2b3c4..0000000"]
    elif git and draw(st.booleans()):
        lines.append("index 1a2b3c4..5d6e7f8 100644")
    lines.append("--- /dev/null" if kind == "new" else f"--- a/{path}")
    lines.append("+++ /dev/null" if kind == "deleted" else f"+++ b/{path}")
    for hunk in draw(st.lists(hunks(), min_size=1, max_size=3)):
        lines += hunk
    return lines


@st.composite
def diffs(draw) -> str:
    """A unified diff of one to three files, ending in a newline."""
    git = draw(st.booleans())
    lines: list[str] = []
    for file_lines in draw(st.lists(file_diffs(git), min_size=1, max_size=3)):
        lines += file_lines
    return "\n".join(lines) + "\n"


def _prose(lines: st.SearchStrategy[str]) -> st.SearchStrategy[str]:
    """Lines of prose, none of them a fence line of its own."""
    # Join first, then reject a physical line that is a fence, including one with leading
    # whitespace. Filtering the raw element misses a newline or other splitlines break inside it.
    joined = st.lists(lines, max_size=5).map(lambda ls: "".join(line + "\n" for line in ls))
    return joined.filter(
        lambda text: not any(line.lstrip().startswith("```") for line in text.splitlines())
    )


# Around a fenced diff the prose can say anything, a line that looks like the start of a diff included.
fenced_prose = _prose(st.one_of(line_text, st.sampled_from(["--- see below", "@@ -1 +1 @@", "diff --git a/x b/x", ""])))
# Around an inline diff the reply has no line that starts a diff before it, and the line after it is prose.
STARTS_A_DIFF = ("diff --git ", "--- ", "@@ ")
prose_before_inline = _prose(line_text.filter(lambda line: not line.startswith(STARTS_A_DIFF)))
PROSE_OPENERS = ["Hope that helps.", "This fixes the bug:", "Note: untested", "1. apply it", "> quoted", "# Next", "Thanks!"]
prose_after_inline = st.one_of(
    st.just(""),
    st.builds(lambda blanks, opener, rest: "\n" * blanks + opener + "\n" + rest,
              st.integers(min_value=0, max_value=3), st.sampled_from(PROSE_OPENERS), fenced_prose),
)
fence_infos = st.sampled_from(["", "diff", "patch", " diff", "diff title=fix.patch", "udiff", "c++"])


class ExtractPatch(unittest.TestCase):
    @given(reply=st.one_of(any_text, st.builds(lambda a, d, b: a + d + b, any_text, diffs(), any_text),
                           st.lists(st.sampled_from(["```", "```diff", "--- a/x", "+++ b/x", "@@ -1 +1 @@", "-a", "+b",
                                                     " ", "", "words", "---", "\r", "```  "]), max_size=12)
                           .map("\n".join)))
    @example(reply="```\n```")
    @example(reply="--- ")
    @example(reply="@@ \n\n\n")
    @example(reply="```diff\n\n\n@@ -1 +1 @@\n\n\n```")
    def test_never_raises_and_a_found_patch_ends_in_a_newline(self, reply) -> None:
        patch = extract_patch(reply)
        self.assertIsInstance(patch, str)
        if patch:
            self.assertTrue(patch.endswith("\n"), repr(patch))
            self.assertTrue(patch.strip("\n"), repr(patch))  # never only blank lines
            self.assertFalse(patch.startswith("\n") or patch.endswith("\n\n"), repr(patch))

    @given(diff=diffs(), before=fenced_prose, after=fenced_prose, info=fence_infos,
           trailing=st.sampled_from(["", " ", "\t "]), pad=st.sampled_from(["", "\n", "\n\n"]))
    @example(diff="--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\r\n+b\n", before="", after="", info="diff", trailing="", pad="")
    @example(diff="--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\n+b\n \n", before="", after="", info="", trailing="", pad="\n")
    @example(diff="--- a/a\n+++ b/a\n@@ -0 +0 @@\n \r\r\n", before="", after="", info="", trailing="", pad="")
    def test_a_fenced_diff_comes_back_as_it_went_in(self, diff, before, after, info, trailing, pad) -> None:
        reply = f"{before}```{info}\n{pad}{diff}{pad}```{trailing}\n{after}"
        want = diff.replace("\r\n", "\n")
        self.assertEqual(extract_patch(reply), want)
        if "\r" not in reply:  # the same reply with CRLF line ends
            self.assertEqual(extract_patch(reply.replace("\n", "\r\n")), want)
        # And the patch itself reads as a patch. "\r\r\n" leaves a "\r\n" behind, which the second pass turns into "\n".
        self.assertEqual(extract_patch(want), want.replace("\r\n", "\n"))

    @given(diff=diffs(), before=prose_before_inline, after=prose_after_inline)
    @example(diff="--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\x0c\n+b c\n", before="Here it is:\n", after="\nThanks!\n")
    @example(diff="--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\n+b\n \n", before="", after="\n\nHope that helps.\n")
    @example(diff="--- a/a\n+++ b/a\n@@ -0 +0 @@\n \r\r\n", before="", after="")
    def test_an_inline_diff_comes_back_as_it_went_in(self, diff, before, after) -> None:
        want = diff.replace("\r\n", "\n")
        self.assertEqual(extract_patch(before + diff + after), want)
        self.assertEqual(extract_patch(want), want.replace("\r\n", "\n"))

    @given(diff=diffs(), before=prose_before_inline)
    def test_an_inline_diff_stops_at_a_closing_fence(self, diff, before) -> None:
        """A reply that opens a fence mid-line (so it is not a fenced block) still ends the diff at the fence."""
        reply = f"{before}Patch: ```diff\n{diff}```\nDone.\n"
        self.assertEqual(extract_patch(reply), diff.replace("\r\n", "\n"))


if __name__ == "__main__":
    unittest.main()
