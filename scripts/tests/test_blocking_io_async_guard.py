"""Blocking-I/O-in-async class guard (ai-code-auditor pack-class-blocking-io-async). Stdlib only:

    python3 -m unittest discover -s scripts/tests

CI runs ruff's blocking-call rules (``ASYNC210``, ``ASYNC220``-``222``, ``ASYNC230``,
``ASYNC240``, ``ASYNC250``, ``ASYNC251``) over the services' code. Inside an ``async def`` a
blocking call stalls the event loop, and with it every other request: ``time.sleep``, built-in
``open()``, ``subprocess``/``os.system``, ``requests``/``urllib.request``, ``input()``, and
``pathlib.Path`` file I/O. Move it to ``asyncio.to_thread`` (or a sync helper run there), or use
the async equivalent. A deliberate one is marked ``# noqa: ASYNC<code> <reason>``.

This test is the same rule in stdlib for the calls ruff catches by name; for ``Path`` I/O it
follows ``Path(...)`` calls and names assigned from one in the same function (ruff infers more).
A name is resolved through the module's imports first, so ``from time import sleep``,
``import requests as r`` and ``from subprocess import run as sh`` are the calls they alias.
A nested ``def`` is its own scope: it runs wherever it is handed. It fires on
``fixtures/blocking_io_async_guard/unguarded.py``, stays quiet on ``guarded.py``, and finds
nothing unmarked in the services.
"""

import ast
import re
import unittest

from _guard_scan import FIXTURES, REPO, SERVICE_DIRS, python_files

_BLOCKING_CALLS = {
    "time.sleep", "open", "input", "os.system", "os.popen",
    "subprocess.run", "subprocess.call", "subprocess.check_call", "subprocess.check_output", "subprocess.Popen",
    "urllib.request.urlopen", "requests.get", "requests.post", "requests.put", "requests.patch",
    "requests.delete", "requests.head", "requests.request",
}
_PATH_IO = {"read_text", "write_text", "read_bytes", "write_bytes", "open", "exists", "is_file", "is_dir",
            "stat", "unlink", "mkdir", "rmdir", "touch", "iterdir", "glob", "rglob", "rename", "replace"}


def _own_nodes(fn: ast.AST):
    """Nodes of *fn*'s body, not descending into nested functions, lambdas or classes."""
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _import_table(tree: ast.AST) -> dict[str, str]:
    """Local name -> the dotted name it was imported as (``r`` -> ``requests``, ``sh`` -> ``subprocess.run``)."""
    table = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    table[alias.asname] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                table[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return table


def _resolve(func: ast.AST, imports: dict[str, str]) -> str:
    """*func*'s source text with its first name replaced by what that name was imported as."""
    callee = ast.unparse(func)
    head, dot, rest = callee.partition(".")
    return imports[head] + dot + rest if head in imports else callee


def _is_path_call(node: ast.AST, imports: dict[str, str]) -> bool:
    return isinstance(node, ast.Call) and _resolve(node.func, imports) in {"Path", "pathlib.Path"}


def violations(source: str, name: str = "<src>") -> list[str]:
    lines = source.splitlines()
    out = []
    tree = ast.parse(source)
    imports = _import_table(tree)
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.AsyncFunctionDef):
            continue
        own = list(_own_nodes(fn))
        path_names = {t.id for n in own if isinstance(n, ast.Assign) and _is_path_call(n.value, imports)
                      for t in n.targets if isinstance(t, ast.Name)}
        for node in own:
            if not isinstance(node, ast.Call):
                continue
            callee = _resolve(node.func, imports)
            blocking = callee in _BLOCKING_CALLS
            if isinstance(node.func, ast.Attribute) and node.func.attr in _PATH_IO:
                recv = node.func.value
                blocking = blocking or _is_path_call(recv, imports) or (isinstance(recv, ast.Name) and recv.id in path_names)
            if blocking and not re.search(r"#\s*noqa:\s*ASYNC\d+\b\s*\S.{9,}", lines[node.lineno - 1]):
                out.append(f"{name}:{node.lineno}: blocking {callee}() in async def {fn.name}")
    return out


class BlockingIoAsyncGuardTests(unittest.TestCase):
    def test_fires_on_the_unguarded_fixture(self) -> None:
        found = violations((FIXTURES / "blocking_io_async_guard" / "unguarded.py").read_text())
        self.assertEqual(len(found), 6, "\n".join(found))

    def test_resolves_aliased_and_from_imported_names(self) -> None:
        src = (
            "import requests as r\n"
            "from time import sleep\n"
            "from subprocess import run as sh\n"
            "from pathlib import Path as P\n"
            "from asyncio import sleep as asleep\n"
            "async def handler(path):\n"
            "    sleep(1)\n"
            "    r.get('http://example.invalid')\n"
            "    sh(['true'])\n"
            "    P(path).read_text()\n"
            "    await asleep(1)\n"
        )
        found = violations(src)
        self.assertEqual(sorted(int(f.split(":")[1]) for f in found), [7, 8, 9, 10],
                         "\n".join(found))

    def test_silent_on_the_guarded_fixture(self) -> None:
        self.assertEqual(violations((FIXTURES / "blocking_io_async_guard" / "guarded.py").read_text()), [])

    def test_services_do_not_block_the_loop(self) -> None:
        found = []
        for path in python_files(*SERVICE_DIRS):
            found += violations(path.read_text(encoding="utf-8"), str(path.relative_to(REPO)))
        self.assertEqual(found, [], "\n".join(found))


if __name__ == "__main__":
    unittest.main()
