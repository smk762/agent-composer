"""Property tests for media storage paths (#145): ``_confine``, ``_safe_filename``, ``_safe_ext`` and
``_rel_path`` in ``app.storage``, and the two stores' own checks built on them.

Every stored path is ``user/generation/name``. The text checks are compared with a model of "one plain path
component" written here, and with ``posixpath``. The local store also resolves the path on disk, so that part
runs against generated directory trees with links in them and asks the file system what happened: nothing is
read from, written to or deleted from a directory outside the media directory.

No network: the MinIO store never talks to its client here.
"""

import os
import posixpath
import shutil
import tempfile
import unittest
from pathlib import Path, PurePosixPath

import conftest  # noqa: F401  hypothesis profiles (unittest does not load conftest.py itself)
from hypothesis import example, given
from hypothesis import strategies as st

from app.storage import LocalMediaStore, MinioMediaStore, _confine, _rel_path, _safe_ext, _safe_filename

any_text = st.text(st.characters(exclude_categories=[]), max_size=40)
# Components that stress a path check, next to arbitrary text.
COMPONENTS = ["u", "g", "name.png", "", ".", "..", "...", "a/b", "/", "a\\b", "\\", "a\x00b", " ", "~", "C:", ".hidden"]
components = st.one_of(st.sampled_from(COMPONENTS), any_text)
path_texts = st.one_of(
    st.lists(components, max_size=5).map("/".join),
    st.lists(st.sampled_from(COMPONENTS), min_size=3, max_size=3).map("/".join),
    any_text,
)


def _plain(component: str) -> bool:
    """The model: one path component that names a child of a directory and nothing else."""
    return component not in ("", ".", "..") and not any(c in component for c in "/\\\x00")


class Confine(unittest.TestCase):
    @given(path=path_texts, user_id=st.one_of(st.none(), components))
    @example(path="u/g/..", user_id="u")
    @example(path="u//name", user_id="u")
    @example(path="/u/g", user_id=None)
    @example(path="u/g/name/", user_id="u")
    @example(path="u/g\\..\\..\\x/name", user_id="u")
    def test_a_returned_path_is_normalised_relative_three_parts_and_the_users(self, path, user_id) -> None:
        got = _confine(path, user_id=user_id)
        parts = path.split("/")
        if len(parts) == 3 and all(_plain(p) for p in parts) and user_id in (None, parts[0]):
            self.assertEqual(got, path)  # a well-formed path is never refused
        else:
            self.assertIsNone(got, repr(path))
            return
        self.assertEqual(posixpath.normpath(got), got)
        self.assertFalse(posixpath.isabs(got))
        self.assertEqual(PurePosixPath(got).parts, tuple(parts))
        self.assertNotIn("\\", got)
        self.assertNotIn("\x00", got)
        # Joined to any root it stays under it, without touching the disk.
        self.assertEqual(posixpath.normpath(posixpath.join("/root", got)), "/root/" + got)

    @given(value=st.one_of(st.none(), st.integers(), st.binary(max_size=8), st.lists(st.text(max_size=3), max_size=3)))
    def test_anything_but_text_is_refused(self, value) -> None:
        self.assertIsNone(_confine(value))


class SafeNames(unittest.TestCase):
    @given(filename=st.one_of(path_texts, st.none()))
    @example(filename="a.png\n/")
    @example(filename="..\\..\\etc\\passwd")
    @example(filename=" .. ")
    @example(filename="dir/.")
    def test_safe_filename_is_always_one_plain_component(self, filename) -> None:
        name = _safe_filename(filename)
        self.assertTrue(_plain(name), repr(name))
        self.assertEqual(_confine(f"u/g/{name}", user_id="u"), f"u/g/{name}")

    @given(filename=st.one_of(path_texts, st.none(), st.builds(lambda stem, ext, tail: f"{stem}.{ext}{tail}", any_text,
                                                             st.text(st.sampled_from("aZ09_-. \né"), max_size=18),
                                                             st.sampled_from(["", "/", "\n", "\n/", " /"]))))
    @example(filename="a.png\n/")  # the name's last character was a newline, and the extension kept it
    @example(filename="a." + "x" * 17)
    @example(filename="archive.tar.gz")
    def test_safe_ext_is_empty_or_a_dot_and_up_to_16_ascii_letters_or_digits(self, filename) -> None:
        ext = _safe_ext(filename)
        if ext:
            self.assertEqual(ext[0], ".")
            self.assertTrue(1 <= len(ext) - 1 <= 16, repr(ext))
            self.assertTrue(all(c.isascii() and c.isalnum() for c in ext[1:]), repr(ext))
            self.assertTrue(_safe_filename(filename).endswith(ext))

    @given(user_id=components, generation_id=components, name=components)
    @example(user_id="u", generation_id="g", name="a/b")
    @example(user_id="u/g", generation_id="x", name="n")
    def test_rel_path_returns_a_confined_path_or_raises_value_error(self, user_id, generation_id, name) -> None:
        args = {"user_id": user_id, "generation_id": generation_id, "name": name}
        bad = [arg for arg, value in args.items() if not _plain(value)]
        if bad:
            with self.assertRaises(ValueError) as caught:
                _rel_path(**args)
            message = str(caught.exception)
            self.assertEqual(message.split(" must ")[0].split(", "), bad)  # it names the arguments at fault
            return
        rel = _rel_path(**args)
        self.assertEqual(rel, f"{user_id}/{generation_id}/{name}")
        self.assertEqual(_confine(rel, user_id=user_id), rel)


def _minio(prefix: str) -> MinioMediaStore:
    return MinioMediaStore(endpoint_url="http://minio.invalid:9000", region="us-east-1", bucket="b",
                           access_key_id="k", secret_access_key="s", use_ssl=False, key_prefix=prefix)


class MinioKeys(unittest.TestCase):
    @given(prefix=st.sampled_from(["", "media", "/media/", "a/b"]), key=path_texts, user_id=components,
           under_prefix=st.booleans())
    def test_a_key_is_used_only_under_the_prefix_and_the_user(self, prefix, key, user_id, under_prefix) -> None:
        store = _minio(prefix)
        clean = prefix.strip("/")
        if under_prefix and clean:
            key = f"{clean}/{key}"
        got = store._confined_key(key, user_id=user_id)
        rel = key[len(clean) + 1:] if clean and key.startswith(clean + "/") else (None if clean else key)
        parts = [] if rel is None else rel.split("/")
        if len(parts) == 3 and all(_plain(p) for p in parts) and parts[0] == user_id:
            self.assertEqual(got, key)
        else:
            self.assertIsNone(got, repr(key))

    @given(prefix=st.sampled_from(["", "media", "a/b"]), user_id=components, generation_id=components,
           filename=st.one_of(path_texts, st.none()))
    def test_a_new_key_is_the_users_or_a_value_error(self, prefix, user_id, generation_id, filename) -> None:
        store = _minio(prefix)
        try:
            key = store.new_path(user_id=user_id, generation_id=generation_id, filename=filename)
        except ValueError:
            self.assertFalse(_plain(user_id) and _plain(generation_id))  # the filename is never the reason
            return
        self.assertEqual(store._confined_key(key, user_id=user_id), key)


# ── the local store, on disk ────────────────────────────────────────────────

NAMES = ["u", "g", "n", "loop", "out", "x"]
keys = st.lists(st.sampled_from(NAMES), min_size=3, max_size=3).map("/".join)
link_targets = st.one_of(
    st.lists(st.sampled_from([*NAMES, "..", ".", "outside"]), min_size=1, max_size=4).map("/".join),
    st.sampled_from(["../outside", "../outside/g", "../outside/g/n", "loop/../out", "/OUTSIDE", "/OUTSIDE/g"]),
)
entries = st.lists(
    st.tuples(st.lists(st.sampled_from(NAMES), min_size=1, max_size=3).map("/".join),
              st.one_of(st.just("dir"), st.just("file"), link_targets)),
    max_size=6,
)
SECRET, DATA = b"outside the media directory", b"written by the store"


def _snapshot(top: Path) -> dict[str, bytes | None]:
    """Every path under ``top`` (not following links) with its content, None for a directory."""
    found: dict[str, bytes | None] = {}
    for folder, dirs, files in os.walk(top):
        for name in dirs:
            found[os.path.join(folder, name)] = None
        for name in files:
            path = os.path.join(folder, name)
            found[path] = os.readlink(path).encode() if os.path.islink(path) else Path(path).read_bytes()
    return found


class LocalStoreOnDisk(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="storage-prop-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _tree(self, tree) -> tuple[Path, Path]:
        """A media directory holding ``tree``, next to an ``outside`` directory the store must leave alone."""
        base = Path(tempfile.mkdtemp(dir=self.tmp))
        root, outside = base / "root", base / "outside"
        root.mkdir()
        for rel in ("g", "u/g"):
            (outside / rel).mkdir(parents=True)
        for rel in ("n", "g/n", "u/g/n"):
            (outside / rel).write_bytes(SECRET)
        for rel, kind in tree:
            path = root / rel
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                if kind == "dir":
                    path.mkdir()
                elif kind == "file":
                    path.write_bytes(b"inside")
                else:
                    path.symlink_to(kind.replace("/OUTSIDE", str(outside)))
            except OSError:
                pass  # noqa: S110 the entry collides with an earlier one (or sits under a link): the tree is what it is
        return root, outside

    @given(tree=entries, key=keys)
    # Trees that failed before the path was resolved until it stops changing.
    @example(tree=[("loop", "loop"), ("out", "../outside"), ("u", "loop/../out")], key="u/g/n")
    @example(tree=[("loop", "loop"), ("out", "../outside"), ("u/g", "../loop/../out/g")], key="u/g/n")
    @example(tree=[("u", "../outside/u")], key="u/g/n")
    @example(tree=[("u/g/n", "/OUTSIDE/n")], key="u/g/n")
    @example(tree=[("u", "u")], key="u/g/n")
    @example(tree=[("u", "x"), ("x", "u")], key="u/g/n")
    def test_nothing_is_read_written_or_deleted_outside_the_media_directory(self, tree, key) -> None:
        root, outside = self._tree(tree)
        try:
            before = _snapshot(outside)
            store = LocalMediaStore(str(root))
            user_id = key.split("/")[0]

            full = store._full_path(key, user_id=user_id)  # None or a path; never an error
            if full is not None:
                self.assertTrue(full.is_relative_to(root.resolve()), full)
            self.assertNotEqual(store._read(key, user_id), SECRET)
            try:
                store._write(key, DATA, user_id)
            except (ValueError, OSError):
                pass  # noqa: S110 refused, or the tree has a file where a directory is needed
            self.assertEqual(_snapshot(outside), before, "a write changed the outside directory")
            store._unlink(key, user_id)
            self.assertEqual(_snapshot(outside), before, "a delete changed the outside directory")
        finally:
            shutil.rmtree(root.parent, ignore_errors=True)

    @given(key=keys, data=st.binary(max_size=64))
    def test_in_a_plain_tree_a_write_is_read_back_and_deleted(self, key, data) -> None:
        """The check refuses nothing it should allow: no links, so every well-formed key works."""
        root, _ = self._tree([])
        try:
            store = LocalMediaStore(str(root))
            user_id = key.split("/")[0]
            store._write(key, data, user_id)
            self.assertEqual((root / key).read_bytes(), data)
            self.assertEqual(store._read(key, user_id), data)
            self.assertIsNone(store._read(key, user_id + "x"))
            store._unlink(key, user_id)
            self.assertFalse((root / key).exists())
        finally:
            shutil.rmtree(root.parent, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
