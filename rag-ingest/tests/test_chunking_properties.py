"""Property tests for chunking (#145): ``chunk_text`` and ``_point_id`` in ``app.ingest_pipeline``, and
``chunk_code`` in ``app.code_chunker``.

The example tests chunk a few documents; these generate text and source files (with small size limits, so a
few hundred characters already span several chunks) and check what must hold for any of them: every
non-blank character lands in some chunk, no chunk is longer than the limit, a code chunk's line numbers
bound its text, and two different chunks never share a point id.

No network and no model: tree-sitter parses from the installed grammars. Without them ``chunk_code``
windows the text, and the same properties hold.
"""

import os
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("INGEST_NONCE_DB", os.path.join(tempfile.mkdtemp(prefix="ingest-test-"), "nonces.db"))

import conftest  # noqa: F401  hypothesis profiles (unittest does not load conftest.py itself)
from hypothesis import example, given
from hypothesis import strategies as st

from app import code_chunker
from app import ingest_pipeline as ip
from app.code_chunker import chunk_code

# A small alphabet repeats itself, so a chunk can match in several places: the hard case for a splitter.
small_text = st.text(st.sampled_from("ab \n\t.\u00a0\u2028"), max_size=120)
any_text = st.text(max_size=200)


def _uncovered(text: str, chunks: list[str]) -> list[int]:
    """Positions of the non-blank characters of ``text`` that no chunk holds.

    The chunks are taken in order, each as a substring of ``text`` that starts no later than the first
    character still waiting: that is what a splitter that loses nothing produces.
    """
    waiting = 0  # everything before this is covered or blank
    for chunk in chunks:
        while waiting < len(text) and text[waiting].isspace():
            waiting += 1
        start = text.rfind(chunk, 0, waiting + len(chunk))
        if start == -1:
            break  # this chunk doesn't continue the text: whatever is left counts as lost
        waiting = max(waiting, start + len(chunk))
    return [i for i in range(waiting, len(text)) if not text[i].isspace()]


class ChunkText(unittest.TestCase):
    @given(text=st.one_of(small_text, any_text), chunk_size=st.integers(min_value=-2, max_value=40),
           overlap=st.integers(min_value=-5, max_value=60))
    @example(text="a b", chunk_size=1, overlap=0)
    @example(text="ab" * 30, chunk_size=7, overlap=7)
    @example(text=" a\u2028\u2028b ", chunk_size=2, overlap=1)
    @example(text="abc", chunk_size=0, overlap=10)
    def test_every_non_blank_character_lands_in_a_chunk_no_longer_than_the_limit(self, text, chunk_size, overlap) -> None:
        chunks = ip.chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        self.assertEqual(_uncovered(text, chunks), [], chunks)
        for chunk in chunks:
            self.assertTrue(chunk and chunk == chunk.strip(), repr(chunk))  # nothing empty, no blank edges
            self.assertIn(chunk, text)
            if chunk_size > 0:
                self.assertLessEqual(len(chunk), chunk_size)
        if chunk_size <= 0:  # no limit: the text is one chunk
            self.assertEqual(chunks, [text.strip()] if text.strip() else [])
        self.assertEqual(bool(chunks), bool(text.strip()))

    @given(text=st.one_of(small_text, any_text), chunk_size=st.integers(min_value=1, max_value=40))
    def test_without_overlap_the_chunks_are_the_text_and_nothing_twice(self, text, chunk_size) -> None:
        chunks = ip.chunk_text(text, chunk_size=chunk_size, overlap=0)
        self.assertEqual("".join("".join(c.split()) for c in chunks), "".join(text.split()))


# ── point ids ───────────────────────────────────────────────────────────────

# "|" separates the fields of the id's base string, so it is in every alphabet here.
field_text = st.one_of(st.none(), st.text(st.sampled_from("ab|1-\"[], "), max_size=6), st.text(max_size=12))
point_keys = st.tuples(field_text, field_text, st.integers(min_value=-3, max_value=50), st.text(max_size=20))


def _same_chunk(key: tuple) -> tuple:
    """A missing source or doc id is the empty one: the only two keys that are meant to share an id."""
    source, doc_id, index, text = key
    return source or "", doc_id or "", index, text


class PointIds(unittest.TestCase):
    @given(one=point_keys, other=point_keys)
    @example(one=("a|b", "c", 0, "t"), other=("a", "b|c", 0, "t"))
    @example(one=("a", "b|1", 2, "t"), other=("a", "b", 1, "t"))
    @example(one=("a", "", 1, "t"), other=("", "a", 1, "t"))
    @example(one=(None, "x", 1, "t"), other=("", "x", 1, "t"))
    @example(one=('["a|", "b", 0, "', "", 0, "t"), other=("a|", "b", 0, "t"))
    def test_two_chunks_share_an_id_only_when_they_are_the_same_chunk(self, one, other) -> None:
        self.assertEqual(ip._point_id(*one) == ip._point_id(*other), _same_chunk(one) == _same_chunk(other))

    @given(key=point_keys)
    def test_an_id_is_a_stable_uuid(self, key) -> None:
        import uuid

        self.assertEqual(ip._point_id(*key), ip._point_id(*key))
        self.assertEqual(str(uuid.UUID(ip._point_id(*key))), ip._point_id(*key))


# ── code ────────────────────────────────────────────────────────────────────

MAX, MIN = 80, 12
names = st.sampled_from(["alpha", "beta", "gamma", "delta", "x", "y1", "résumé"])
statements = st.one_of(
    st.builds("{} = {}".format, names, st.integers(min_value=0, max_value=10**6)),
    st.builds("return {}({})".format, names, names),
    st.builds("# {}".format, st.text(st.sampled_from("ab c\u00e9`"), max_size=30)),
    st.builds('{} = "{}"'.format, names, st.text(st.sampled_from("ab c"), max_size=90)),  # longer than a chunk
    st.just("pass"),
    st.just(""),
)


def _indent(lines: list[str], by: str = "    ") -> list[str]:
    return [by + line if line else line for line in lines]


@st.composite
def functions(draw) -> list[str]:
    head = [f"@{draw(names)}"] if draw(st.booleans()) else []
    head.append(f"def {draw(names)}({', '.join(draw(st.lists(names, max_size=3)))}):")
    return head + _indent(draw(st.lists(statements, min_size=1, max_size=8)))


@st.composite
def classes(draw) -> list[str]:
    lines = [f"class {draw(names).title()}:"]
    for member in draw(st.lists(st.one_of(functions(), st.lists(statements, min_size=1, max_size=3)), min_size=1,
                                max_size=4)):
        lines += _indent(member) + [""]
    return lines


@st.composite
def python_sources(draw) -> str:
    """A Python file: imports, statements, functions (some decorated, some long) and classes with methods."""
    blocks = draw(st.lists(st.one_of(functions(), classes(), st.lists(statements, min_size=1, max_size=4),
                                     st.just(["import os", "from a import b"]), st.just(["", ""])), max_size=6))
    ending = draw(st.sampled_from(["\n", "", "\n\n\n", "\r\n", "  "]))
    return "\n".join(line for block in blocks for line in block) + ending


languages = st.sampled_from(["python", "javascript", "go", "rust", "bash", "text", "", "klingon"])


def _line_span(text: str, start_line: int, end_line: int) -> tuple[int, int]:
    """Offsets [start, end) of lines ``start_line``..``end_line`` (1-based, inclusive) of ``text``."""
    starts = [0] + [i + 1 for i, c in enumerate(text) if c == "\n"]
    start = starts[start_line - 1] if start_line - 1 < len(starts) else len(text)
    end = starts[end_line] if end_line < len(starts) else len(text)
    return start, end


class ChunkCode(unittest.TestCase):
    def setUp(self) -> None:
        for name, value in (("CODE_CHUNK_MAX_CHARS", MAX), ("CODE_CHUNK_MIN_CHARS", MIN)):
            patch = mock.patch.object(code_chunker, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def _check(self, text: str, language: str) -> None:
        chunks = chunk_code(text, language)
        covered = [False] * len(text)
        line_count = text.count("\n") + 1
        for chunk in chunks:
            self.assertTrue(chunk.text)
            self.assertLessEqual(len(chunk.text), MAX, chunk)
            self.assertLessEqual(1, chunk.start_line, chunk)
            self.assertLessEqual(chunk.start_line, chunk.end_line, chunk)
            self.assertLessEqual(chunk.end_line, line_count, chunk)
            # The chunk's text is found in the lines it says it spans, and counts as covering them there.
            start, end = _line_span(text, chunk.start_line, chunk.end_line)
            at = text.find(chunk.text, start, end)
            self.assertNotEqual(at, -1, f"{chunk!r} is not in lines {chunk.start_line}-{chunk.end_line}")
            while at != -1:
                covered[at:at + len(chunk.text)] = [True] * len(chunk.text)
                at = text.find(chunk.text, at + 1, end)
        lost = [i for i, c in enumerate(text) if not c.isspace() and not covered[i]]
        self.assertEqual(lost, [], f"lost {[text[i] for i in lost[:20]]!r}")
        if not text:
            self.assertEqual(chunks, [])
        if language in code_chunker.SPLIT_TYPES:  # parsed files come back in file order
            spans = [(c.start_line, c.end_line) for c in chunks]
            self.assertEqual(spans, sorted(spans))

    @given(source=python_sources())
    @example(source="import os\n\n\ndef f():\n    return 1\n\n\nX = 1\n")
    @example(source="class A:\n    x = 1\n\n    def f(self):\n        pass\n" + "    y = 2\n" * 12)
    @example(source="def f():\n" + "    alpha = 1\n" * 20)
    def test_a_python_file_is_chunked_without_losing_a_character(self, source) -> None:
        self._check(source, "python")

    @given(text=st.one_of(python_sources(), any_text, small_text, st.text(st.sampled_from("ab \n(){}:=#\"'\r\t"), max_size=300)),
           language=languages)
    @example(text="a" * (MAX + 1), language="text")
    @example(text="a" * (2 * MAX - MAX // 10 + 1), language="text")
    @example(text="x = 1\r\ny = 2\r\n", language="python")
    @example(text="\n\n  \n", language="python")
    def test_any_text_in_any_language_is_chunked_without_losing_a_character(self, text, language) -> None:
        self._check(text, language)


if __name__ == "__main__":
    unittest.main()
