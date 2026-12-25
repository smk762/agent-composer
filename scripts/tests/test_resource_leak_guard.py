"""Resource-leak class guard (ai-code-auditor pack-class-resource-leak). Stdlib only:

    python3 -m unittest discover -s scripts/tests

In the services' code, a network client created inside a function and bound to a local name
(``httpx.Client``/``AsyncClient``, ``QdrantClient``/``AsyncQdrantClient``, ``aiohttp.ClientSession``)
holds sockets until it is closed. It must be opened with ``with``/``async with``, closed in that
function on every path (``close()``/``aclose()`` in a ``finally``; a
close outside a ``finally`` doesn't count: an exception before it skips it), or handed on (returned, yielded, or
stored on an object or in a module global that owns its lifetime). A client that is none of
these leaks on every call, and on any exception before a later ``close()``.

The guard checks the client classes above; other handles (files, subprocesses, GPU memory) are
other rules (ruff ``SIM115``, the per-instance packs). A deliberate one is marked
``# resource-leak: <why it is released>``. It fires on ``fixtures/resource_leak_guard/unguarded.py``,
stays quiet on ``guarded.py``, and finds nothing in the services.
"""

import ast
import re
import sys
import unittest
from unittest import mock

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


def _path(fn: ast.AST, target: ast.AST) -> list[ast.AST] | None:
    """The nodes from *fn* (exclusive) down to *target* (exclusive)."""
    for child in ast.iter_child_nodes(fn):
        if child is target:
            return []
        sub = _path(child, target)
        if sub is not None:
            return [child, *sub]
    return None


def _finally_tries(chain: list[ast.AST], close: ast.AST) -> list[ast.Try]:
    return [
        parent
        for parent, child in zip(chain, [*chain[1:], close], strict=True)
        if isinstance(parent, ast.Try) and child in parent.finalbody
    ]


def _contains_node(roots: list[ast.AST], target: ast.AST) -> bool:
    todo = list(roots)
    while todo:
        node = todo.pop()
        if node is target:
            return True
        if not isinstance(node, _SCOPES):
            todo.extend(ast.iter_child_nodes(node))
    return False


def _stmt_lists(node: ast.AST):
    for field in ("body", "orelse", "finalbody"):
        stmts = getattr(node, field, None)
        if isinstance(stmts, list):
            yield stmts
    for handler in getattr(node, "handlers", ()) or ():
        if isinstance(handler.body, list):
            yield handler.body


def _is_trivial_assign(stmt: ast.AST) -> bool:
    """True for a simple local assignment to a constant or an empty container, which cannot raise.
    A name can: reading one that is unbound is a NameError."""
    if not isinstance(stmt, ast.Assign) or any(not isinstance(t, ast.Name) for t in stmt.targets):
        return False
    val = stmt.value
    if isinstance(val, ast.Constant):
        return True
    if isinstance(val, (ast.List, ast.Tuple, ast.Set)) and not val.elts:
        return True
    if isinstance(val, ast.Dict) and not val.keys:
        return True
    return False


def _ends_with_opened(stmt: ast.AST, opened: ast.AST) -> bool:
    """True when *opened* is *stmt* itself or the final statement of an ``if`` branch in *stmt*
    (e.g. ``if owns_client: client = httpx.AsyncClient(...)`` immediately before ``try:``)."""
    if stmt is opened:
        return True
    if isinstance(stmt, ast.If):
        for branch in (stmt.body, stmt.orelse):
            if branch and _ends_with_opened(branch[-1], opened):
                return True
    return False


def _try_covers_opened(fn: ast.AST, try_node: ast.Try, opened: ast.AST) -> bool:
    """True when *try_node*'s ``finally`` runs on every path once *opened* succeeds:
    either *opened* sits inside *try_node*'s protected blocks (body/handlers/orelse),
    or *try_node* follows *opened* in the same statement list with only infallible local
    assignments in between."""
    protected: list[ast.AST] = [*try_node.body, *try_node.orelse]
    for handler in try_node.handlers:
        protected.extend(handler.body)
    if _contains_node(protected, opened):
        return True
    todo: list[ast.AST] = [fn]
    while todo:
        cur = todo.pop()
        for stmts in _stmt_lists(cur):
            for idx, stmt in enumerate(stmts):
                if stmt is try_node:
                    for open_idx in range(idx - 1, -1, -1):
                        if _ends_with_opened(stmts[open_idx], opened):
                            return all(_is_trivial_assign(s) for s in stmts[open_idx + 1:idx])
                    return False
        for child in ast.iter_child_nodes(cur):
            if not isinstance(child, _SCOPES):
                todo.append(child)
    return False


def _closes_on_every_path(fn: ast.AST, close: ast.Call, opened: ast.AST) -> bool:
    """*close* runs whenever the function gets past *opened*: only a ``close()`` in a ``finally``
    whose ``try`` covers *opened* does (a check there, like ``if owns_client:``, is the function's
    own ownership test). Straight-line code after the client is used is skipped by any exception
    in between, the commonest leak (e4ef6d236d). A *close* this can't place under *fn* was never
    verified, so it doesn't count either (f61d6d8d72)."""
    chain = _path(fn, close)
    if chain is None:
        return False
    return any(_try_covers_opened(fn, t, opened) for t in _finally_tries(chain, close))


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _scope_headers(node: ast.AST) -> list[ast.AST]:
    """Expressions on a nested def/lambda/class header evaluated in the enclosing scope."""
    parts: list[ast.AST] = []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        parts.extend(node.decorator_list)
        if node.returns is not None:
            parts.append(node.returns)
        parts.extend(node.args.defaults)
        parts.extend(d for d in node.args.kw_defaults if d is not None)
        all_args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        if node.args.vararg is not None:
            all_args.append(node.args.vararg)
        if node.args.kwarg is not None:
            all_args.append(node.args.kwarg)
        parts.extend(a.annotation for a in all_args if a.annotation is not None)
    elif isinstance(node, ast.Lambda):
        parts.extend(node.args.defaults)
        parts.extend(d for d in node.args.kw_defaults if d is not None)
    elif isinstance(node, ast.ClassDef):
        parts.extend(node.decorator_list)
        parts.extend(node.bases)
        parts.extend(kw.value for kw in node.keywords)
    return parts


def _own_nodes(fn: ast.AST):
    """Every node in *fn*'s own scope: nested function, lambda and class bodies are theirs, not
    its, while their header expressions (decorators, defaults, bases, annotations) execute in
    *fn*'s scope at definition time."""
    todo = list(ast.iter_child_nodes(fn))
    while todo:
        node = todo.pop()
        yield node
        if isinstance(node, _SCOPES):
            todo.extend(_scope_headers(node))
        else:
            todo.extend(ast.iter_child_nodes(node))


def _released(fn: ast.AST, var: str, opened: ast.AST | None = None) -> bool:
    for node in _own_nodes(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in {"close", "aclose"} and ast.unparse(node.func.value) == var:
            if opened is None or _closes_on_every_path(fn, node, opened):
                return True
            continue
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


def _bound_name(target: ast.AST) -> str | None:
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return ast.unparse(target)
    return None


def _unpacked(target: ast.AST, value: ast.AST) -> list[tuple[str, ast.AST]]:
    """(name, value) pairs of one assignment target. Tuple elements are matched one to one from both
    ends up to a starred element; between those, any name may get any value, so each is paired with all."""
    if isinstance(target, ast.Starred):
        target = target.value
    if not isinstance(target, (ast.Tuple, ast.List)):
        name = _bound_name(target)
        return [(name, value)] if name else []
    if not isinstance(value, (ast.Tuple, ast.List)):
        return [pair for elt in target.elts for pair in _unpacked(elt, value)]
    targets, values = list(target.elts), list(value.elts)
    out: list[tuple[str, ast.AST]] = []
    for end in (0, -1):
        while targets and values and not isinstance(targets[end], ast.Starred) \
                and not isinstance(values[end], ast.Starred):
            out += _unpacked(targets.pop(end), values.pop(end))
    for elt in targets:
        for v in values:
            out += _unpacked(elt, v.value if isinstance(v, ast.Starred) else v)
    return out


def _assignment_bindings(node: ast.AST) -> list[tuple[str, ast.AST]]:
    """Local, annotated and attribute bindings of a client, including tuple unpacking."""
    if isinstance(node, ast.AnnAssign):
        return _unpacked(node.target, node.value) if node.value is not None else []
    if not isinstance(node, ast.Assign):
        return []
    return [pair for target in node.targets for pair in _unpacked(target, node.value)]


def violations(source: str, name: str = "<src>") -> list[str]:
    lines = source.splitlines()
    out = []
    for fn in ast.walk(ast.parse(source)):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in _own_nodes(fn):
            for var, value in _assignment_bindings(node):
                cls = _client_class(value)
                if not cls:
                    continue
                # Storing the client on an object hands it on: the owner closes it later
                # (guarded fixture Store.__init__). Locals and annotated locals still need a close.
                if "." in var:
                    continue
                if not _released(fn, var, node) and not _MARK.search(lines[node.lineno - 1]):
                    out.append(f"{name}:{node.lineno}: {cls} bound to {var!r} in {fn.name}() is never closed")
    return out


class ResourceLeakGuardTests(unittest.TestCase):
    def test_fires_on_the_unguarded_fixture(self) -> None:
        self.assertEqual(len(violations((FIXTURES / "resource_leak_guard" / "unguarded.py").read_text(encoding="utf-8"))), 2)

    def test_silent_on_the_guarded_fixture(self) -> None:
        self.assertEqual(violations((FIXTURES / "resource_leak_guard" / "guarded.py").read_text(encoding="utf-8")), [])

    def test_annotated_attribute_and_tuple_bindings_are_checked(self) -> None:
        # pack-agent-composer-d30713970d: AnnAssign, attribute and tuple targets used to be skipped.
        annotated = (
            "import httpx\n\ndef f(u):\n"
            "    c: httpx.Client = httpx.Client()\n"
            "    return c.get(u)\n"
        )
        unpacked = (
            "import httpx\n\ndef f(u):\n"
            "    c, n = httpx.Client(), 1\n"
            "    return c.get(u)\n"
        )
        for source in (annotated, unpacked):
            with self.subTest(source=source):
                found = violations(source)
                self.assertEqual(len(found), 1, found)
        # Attribute store hands the client to the object, same as the guarded fixture.
        handed = (
            "import httpx\n\ndef f(self, u):\n"
            "    self._client = httpx.Client()\n"
            "    return self._client.get(u)\n"
        )
        self.assertEqual(violations(handed), [])
        closed = (
            "import httpx\n\ndef f(u):\n"
            "    c: httpx.Client = httpx.Client()\n"
            "    try:\n"
            "        return c.get(u)\n"
            "    finally:\n"
            "        c.close()\n"
        )
        self.assertEqual(violations(closed), [])

    def test_unpacking_around_a_starred_element_is_checked(self) -> None:
        # pack-agent-composer-a859d9893e: a starred value used to drop every binding of the statement.
        for line, names in (
            ("a, c = *xs, httpx.Client()", {"c"}),
            ("c, a = httpx.Client(), *xs", {"c"}),
            ("a, b, d = *xs, httpx.Client(), *xs", {"a", "b", "d"}),
            ("(a, c), b = (1, httpx.Client()), 2", {"c"}),
            ("a, *cs = 1, httpx.Client()", {"cs"}),
        ):
            with self.subTest(line=line):
                found = violations(f"import httpx\n\ndef f(xs):\n    {line}\n    return 1\n")
                self.assertEqual({v.split("bound to '")[1].split("'")[0] for v in found}, names, found)
        self.assertEqual(violations("import httpx\n\ndef f(xs):\n    a, b = *xs, 1\n    return a\n"), [])

    def test_a_name_read_between_open_and_try_can_raise(self) -> None:
        # pack-agent-composer-454a75194c: an unbound name raises NameError, and the finally never runs.
        source = (
            "import httpx\n\ndef f(u):\n"
            "    c = httpx.Client()\n"
            "    x = {value}\n"
            "    try:\n"
            "        return c.get(u)\n"
            "    finally:\n"
            "        c.close()\n"
        )
        self.assertEqual(len(violations(source.format(value="maybe_unbound"))), 1)
        for value in ("None", "[]", "{}"):
            with self.subTest(value=value):
                self.assertEqual(violations(source.replace("{value}", value)), [])

    # pack-agent-composer-57f194042d
    def test_a_close_on_only_some_paths_does_not_count(self) -> None:
        head = "import httpx\n\ndef f(u, x):\n    c = httpx.Client()\n"
        for body in (
            "    r = c.get(u)\n    if x:\n        c.close()\n    return r\n",
            "    try:\n        return c.get(u)\n    except Exception:\n        c.close()\n        raise\n",
            "    if x:\n        return None\n    r = c.get(u)\n    c.close()\n    return r\n",
            "    r = c.get(u)\n    x and c.close()\n    return r\n",
            # pack-agent-composer-e4ef6d236d: c.get() raising skips a straight-line close.
            "    r = c.get(u)\n    c.close()\n    return r\n",
            # pack-agent-composer-2aacb90204: a finally in an unrelated branch or after a raising
            # call doesn't cover the client.
            "    if x:\n        try:\n            c.get(u)\n        finally:\n            c.close()\n    return c.get(u)\n",
            "    r = c.get(u)\n    try:\n        pass\n    finally:\n        c.close()\n    return r\n",
        ):
            with self.subTest(body=body):
                self.assertEqual(len(violations(head + body)), 1, violations(head + body))
        # pack-agent-composer-2aacb90204: a finally that finishes before the client is even opened.
        before = (
            "import httpx\n\n"
            "def f(u, c=None):\n"
            "    try:\n"
            "        pass\n"
            "    finally:\n"
            "        if c:\n"
            "            c.close()\n"
            "    c = httpx.Client()\n"
            "    return c.get(u)\n"
        )
        self.assertEqual(len(violations(before)), 1, violations(before))

    def test_a_close_on_every_path_counts(self) -> None:
        head = "import httpx\n\ndef f(u, x):\n    c = httpx.Client()\n"
        for body in (
            "    try:\n        if x:\n            return None\n        return c.get(u)\n    finally:\n        if c:\n            c.close()\n",
        ):
            with self.subTest(body=body):
                self.assertEqual(violations(head + body), [])
        inside_try = (
            "import httpx\n\n"
            "def f(u):\n"
            "    c = None\n"
            "    try:\n"
            "        c = httpx.Client()\n"
            "        return c.get(u)\n"
            "    finally:\n"
            "        if c:\n"
            "            c.close()\n"
        )
        self.assertEqual(violations(inside_try), [])

    def test_a_close_that_cannot_be_placed_in_the_function_does_not_count(self) -> None:
        # pack-agent-composer-f61d6d8d72: a missing path read as "straight-line, closes on every path".
        fn = ast.parse("def f():\n    c = make()\n    use(c)\n").body[0]
        stray = ast.parse("c.close()").body[0].value  # from another tree
        self.assertFalse(_closes_on_every_path(fn, stray, fn.body[0]))

    def test_this_module_does_not_import_itself_by_name(self) -> None:
        # pack-agent-composer-4575d02017: that needs scripts/tests on sys.path, which is the runner's choice.
        inner = ResourceLeakGuardTests("test_a_close_that_cannot_be_placed_in_the_function_does_not_count")
        result = unittest.TestResult()
        with mock.patch.dict(sys.modules, {"test_resource_leak_guard": None}):
            inner.run(result)
        self.assertTrue(result.wasSuccessful(), result.errors or result.failures)

    def test_a_closure_is_checked_once_in_its_own_scope(self) -> None:
        nested = ("import httpx\n\ndef outer():\n    def inner():\n        c = httpx.Client()\n"
                  "        return c.get('u')\n    return inner\n")
        found = violations(nested)
        self.assertEqual(len(found), 1, found)
        self.assertIn("in inner()", found[0])
        # A closure returning the client doesn't hand on the outer function's own client.
        handed = ("import httpx\n\ndef outer():\n    c = httpx.Client()\n"
                  "    def peek():\n        return c\n    return peek().get('u')\n")
        found = violations(handed)
        self.assertEqual(len(found), 1, found)
        self.assertIn("in outer()", found[0])

    def test_nested_scope_headers_belong_to_enclosing_scope(self) -> None:
        # pack-agent-composer-a6e73ad3a1: decorators, defaults, and class bases run when the outer
        # function defines the inner scope, so _own_nodes must visit them while skipping the inner body.
        src = (
            "def outer():\n"
            "    @dec(in_dec)\n"
            "    def inner(x=in_default, *, y=in_kwdefault) -> in_ret:\n"
            "        in_body()\n"
            "    class Local(in_base, k=in_kw):\n"
            "        in_class_body()\n"
            "    f = lambda a=in_lambda_default: in_lambda_body()\n"
        )
        fn = ast.parse(src).body[0]
        names = {n.id for n in _own_nodes(fn) if isinstance(n, ast.Name)}
        for expected in ("in_dec", "in_default", "in_kwdefault", "in_ret", "in_base", "in_kw", "in_lambda_default"):
            self.assertIn(expected, names)
        for excluded in ("in_body", "in_class_body", "in_lambda_body"):
            self.assertNotIn(excluded, names)

    def test_services_close_their_clients(self) -> None:
        files = list(python_files(*SERVICE_DIRS))
        # A renamed or misspelled service dir must fail here, not pass having checked nothing.
        self.assertTrue(files, f"no Python files found under {SERVICE_DIRS}")
        found = []
        for path in files:
            found += violations(path.read_text(encoding="utf-8"), str(path.relative_to(REPO)))
        self.assertEqual(found, [], "\n".join(found))

    def test_an_empty_scan_fails_instead_of_passing(self) -> None:
        inner = ResourceLeakGuardTests("test_services_close_their_clients")
        with mock.patch.dict(self.test_services_close_their_clients.__func__.__globals__, SERVICE_DIRS=("no-such-service-dir",)):
            result = unittest.TestResult()
            inner.run(result)
        self.assertEqual(len(result.failures), 1, result.failures or result.errors)

    def test_starred_tuple_unpacking_does_not_crash(self) -> None:
        lead = "import httpx\n\ndef f():\n    client, *rest = httpx.Client(), 1, 2\n    return client.get('u'), rest\n"
        found = violations(lead)
        self.assertEqual(len(found), 1, found)
        self.assertIn("'client'", found[0])

        trail = "import httpx\n\ndef f():\n    *head, client = 1, 2, httpx.Client()\n    return head, client.get('u')\n"
        found = violations(trail)
        self.assertEqual(len(found), 1, found)
        self.assertIn("'client'", found[0])

        for src in (
            "def f(more):\n    a, b = 1, *more\n    return a, b\n",
            "def f():\n    a, b = 1, 2, 3\n    return a, b\n",
        ):
            with self.subTest(src=src):
                self.assertEqual(violations(src), [])


if __name__ == "__main__":
    unittest.main()
