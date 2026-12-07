"""Resource-leak class guard (ai-code-auditor pack-class-resource-leak). Stdlib only:

    python3 -m unittest discover -s scripts/tests

In the services' code, a network client created inside a function and bound to a local name
(``httpx.Client``/``AsyncClient``, ``QdrantClient``/``AsyncQdrantClient``, ``aiohttp.ClientSession``)
holds sockets until it is closed. It must be opened with ``with``/``async with``, closed in that
function (``close()``/``aclose()``, normally in a ``finally``), or handed on (returned, yielded, or
stored on an object or in a module global that owns its lifetime). A client that is none of
these leaks on every call, and on any exception before a later ``close()``.

The guard checks the client classes above; other handles (files, subprocesses, GPU memory) are
other rules (ruff ``SIM115``, the per-instance packs). A deliberate one is marked
``# resource-leak: <why it is released>``. It fires on ``fixtures/resource_leak_guard/unguarded.py``,
stays quiet on ``guarded.py``, and finds nothing in the services.
"""

import ast
import re
import unittest

from _guard_scan import FIXTURES, MIN_REASON, REPO, SERVICE_DIRS, python_files

_CLIENTS = {"Client", "AsyncClient", "QdrantClient", "AsyncQdrantClient", "ClientSession"}
_MARK = re.compile(rf"#\s*resource-leak:\s*\S.{{{MIN_REASON - 1},}}")


def _client_class(call: ast.AST) -> str | None:
    if isinstance(call, ast.Await):
        call = call.value
    if not isinstance(call, ast.Call):
        return None
    name = ast.unparse(call.func).split(".")[-1]
    return name if name in _CLIENTS else None


def _released(fn: ast.AST, var: str) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in {"close", "aclose"} and ast.unparse(node.func.value) == var:
            return True
        if isinstance(node, (ast.With, ast.AsyncWith)) and any(ast.unparse(i.context_expr) == var for i in node.items):
            return True
        if isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom)) and node.value is not None:
            # The client itself is handed on (alone or in a tuple/list), not a value computed from it.
            items = node.value.elts if isinstance(node.value, (ast.Tuple, ast.List)) else [node.value]
            if any(isinstance(i, ast.Name) and i.id == var for i in items):
                return True
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id == var \
                and any(isinstance(t, (ast.Attribute, ast.Subscript)) for t in node.targets):
            return True
        if isinstance(node, ast.Global) and var in node.names:
            return True
    return False


def violations(source: str, name: str = "<src>") -> list[str]:
    lines = source.splitlines()
    out = []
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                cls = _client_class(node.value)
                var = node.targets[0].id
                if cls and not _released(fn, var) and not _MARK.search(lines[node.lineno - 1]):
                    out.append(f"{name}:{node.lineno}: {cls} bound to {var!r} in {fn.name}() is never closed")
    return out


class ResourceLeakGuardTests(unittest.TestCase):
    def test_fires_on_the_unguarded_fixture(self) -> None:
        self.assertEqual(len(violations((FIXTURES / "resource_leak_guard" / "unguarded.py").read_text())), 2)

    def test_silent_on_the_guarded_fixture(self) -> None:
        self.assertEqual(violations((FIXTURES / "resource_leak_guard" / "guarded.py").read_text()), [])

    def test_services_close_their_clients(self) -> None:
        found = []
        for path in python_files(*SERVICE_DIRS):
            found += violations(path.read_text(encoding="utf-8"), str(path.relative_to(REPO)))
        self.assertEqual(found, [], "\n".join(found))


if __name__ == "__main__":
    unittest.main()
