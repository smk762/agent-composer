"""Fail-open class guard (ai-code-auditor pack-class-fail-open). Stdlib only:

    python3 -m unittest discover -s scripts/tests

A switch that turns a security check off must be off unless someone sets it. If the variable
is missing (a fresh ``.env``, a renamed key, a compose file without it), the check has to stay on.

* **Python**: ``os.getenv(NAME, default)`` / ``os.environ.get(NAME, default)`` where *NAME* is a
  bypass switch (``BYPASS``, ``INSECURE``, ``…_OPEN``, ``ALLOW_ANON``, ``ALLOW_PLAINTEXT``,
  ``DISABLE_AUTH``, ``NO_AUTH``, ``SKIP_VERIFY``/``SKIP_AUTH``/``SKIP_TLS``) and the default is
  truthy. The default must be ``""``, ``"0"``, ``"false"``, ``"no"``, ``"off"`` or ``None``.
  *NAME* may be a literal, a module constant, or a ``+``/f-string of those; a helper that reads
  the variable its caller names (``_env_flag("X_OPEN")``) is checked at each call. A key the
  guard can't resolve fails unless the default is off.
* **Compose**: ``${NAME:-value}`` / ``${NAME-value}`` with a truthy value for such a name.

Other fail-open shapes (a missing token read as "no auth needed", a dependency error read as a
pass) are per-instance packs: their tests live with the code (e.g. the sidecars' admin auth, the
repair validator). A deliberate default is marked ``# fail-open: <why it is safe>``. It fires on
``fixtures/fail_open_flag_guard/unguarded.*``, stays quiet on ``guarded.*``, and finds nothing in
the repo.
"""

import ast
import re
import unittest

from _guard_scan import FIXTURES, MIN_REASON, REPO, compose_files, python_files

_BYPASS = re.compile(r"BYPASS|INSECURE|_OPEN$|ALLOW_ANON|ALLOW_PLAINTEXT|DISABLE_AUTH|NO_AUTH|SKIP_(VERIFY|AUTH|TLS)", re.I)
_OFF = {"", "0", "false", "no", "off", "n", "f"}
_ENV_GET = {"os.getenv", "os.environ.get", "getenv", "environ.get"}
_COMPOSE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):?-([^}]*)\}")
_MARK = re.compile(rf"#\s*fail-open:\s*\S.{{{MIN_REASON - 1},}}")


def _module_strings(tree: ast.Module) -> dict[str, str]:
    """Module-level ``NAME = "literal"`` (or a constant expression of them) bindings."""
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            value = _key(node.value, out)
            if value is not None:
                out[node.targets[0].id] = value
    return out


def _key(node: ast.AST, names: dict[str, str]) -> str | None:
    """The string *node* always evaluates to (a literal, a module constant, a ``+`` or f-string of
    those), else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _key(node.left, names), _key(node.right, names)
        return None if left is None or right is None else left + right
    if isinstance(node, ast.JoinedStr):
        parts = [_key(v.value if isinstance(v, ast.FormattedValue) and v.conversion == -1 and v.format_spec is None
                      else v, names) for v in node.values]
        return None if None in parts else "".join(parts)
    return None


def _env_read(call: ast.Call) -> tuple[ast.AST, ast.AST] | None:
    """``(key, default)`` of an ``os.getenv``/``os.environ.get`` call that has a default."""
    if ast.unparse(call.func) not in _ENV_GET:
        return None
    key: ast.AST | None = None
    if call.args and not isinstance(call.args[0], ast.Starred):
        key = call.args[0]
    else:
        key = next((kw.value for kw in call.keywords if kw.arg == "key"), None)
    if key is None:
        return None
    defaults = [a for a in call.args[1:2] if not isinstance(a, ast.Starred)] + [
        kw.value for kw in call.keywords if kw.arg == "default"
    ]
    return (key, defaults[0]) if defaults else None


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _own_calls(fn: ast.AST):
    """Yield ``ast.Call`` nodes belonging to *fn*'s own scope, without descending into nested
    function, lambda, or class bodies."""
    todo = list(ast.iter_child_nodes(fn))
    while todo:
        node = todo.pop()
        if isinstance(node, _SCOPES):
            continue
        if isinstance(node, ast.Call):
            yield node
        todo.extend(ast.iter_child_nodes(node))


_Spec = tuple[int, int | None, ast.AST | None, list[str], int]


def _wrappers(tree: ast.Module) -> tuple[dict[str, _Spec], set[int]]:
    """Functions that read the env var their caller names (``def flag(name, default="0"):
    return os.getenv(name, default)``): name -> (key param index, default param index or None,
    the default when the caller passes none, that function's own parameters, how many of those can be
    passed by position: keyword-only ones come last); and the ids of
    those reads (checked at the call sites). The walk is breadth-first, so where names repeat the
    outermost wrapper (the one a bare call resolves to) is kept, with its own parameter list."""
    out, reads = {}, set()
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = [a.arg for a in fn.args.posonlyargs + fn.args.args]
        positional = len(params)
        defaults = dict(zip(params[positional - len(fn.args.defaults):], fn.args.defaults, strict=True))
        kwonly = [a.arg for a in fn.args.kwonlyargs]
        defaults.update(zip(kwonly, fn.args.kw_defaults, strict=True))
        params += kwonly
        for call in _own_calls(fn):
            read = _env_read(call)
            if not (read and isinstance(read[0], ast.Name) and read[0].id in params):
                continue
            key, default = read
            reads.add(id(call))
            if isinstance(default, ast.Name) and default.id in params:
                spec = (params.index(key.id), params.index(default.id), defaults.get(default.id), params, positional)
            else:
                spec = (params.index(key.id), None, default, params, positional)
            out.setdefault(fn.name, spec)
    return out, reads


def _wrapper_read(call: ast.Call, spec: _Spec):
    key_at, default_at, default, params, positional = spec

    def arg(i: int) -> ast.AST | None:
        if i < min(positional, len(call.args)):
            return call.args[i]
        return next((kw.value for kw in call.keywords if kw.arg == params[i]), None)

    key = arg(key_at)
    if default_at is not None and (given := arg(default_at)) is not None:
        default = given
    return (key, default) if key is not None and default is not None else None


def py_violations(source: str, name: str = "<src>") -> list[str]:
    """Env reads of a bypass switch that default on. The key is resolved through module
    constants, ``+`` and f-strings; a read whose key can't be resolved and whose default isn't
    off is reported too (the guard can't tell it isn't a switch). A helper that reads the
    variable its caller names is checked at its call sites, with its own default."""
    lines = source.splitlines()
    tree = ast.parse(source)
    names, (wrappers, wrapper_reads) = _module_strings(tree), _wrappers(tree)
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or id(node) in wrapper_reads:
            continue
        if isinstance(node.func, ast.Name) and node.func.id in wrappers:
            read = _wrapper_read(node, wrappers[node.func.id])
        else:
            read = _env_read(node)
        if not read:
            continue
        key_node, default = read
        key = _key(key_node, names)
        if key is not None and not _BYPASS.search(key):
            continue
        on = not (isinstance(default, ast.Constant) and (default.value is None or str(default.value).strip().lower() in _OFF))
        if on and not _MARK.search(lines[node.lineno - 1]):
            what = key if key is not None else f"{ast.unparse(key_node)} (unresolved key)"
            out.append(f"{name}:{node.lineno}: {what} defaults to {ast.unparse(default)} (must default off)")
    return out


def compose_violations(text: str, name: str = "<compose>") -> list[str]:
    out = []
    for no, line in enumerate(text.splitlines(), 1):
        for var, value in _COMPOSE.findall(line):
            if _BYPASS.search(var) and value.strip().lower() not in _OFF and not _MARK.search(line):
                out.append(f"{name}:{no}: {var} defaults to {value!r} (must default off)")
    return out


class FailOpenFlagGuardTests(unittest.TestCase):
    def test_fires_on_the_unguarded_fixtures(self) -> None:
        d = FIXTURES / "fail_open_flag_guard"
        self.assertEqual(len(py_violations((d / "unguarded.py").read_text())), 4)
        self.assertEqual(len(compose_violations((d / "unguarded.yml").read_text())), 2)

    def test_silent_on_the_guarded_fixtures(self) -> None:
        d = FIXTURES / "fail_open_flag_guard"
        self.assertEqual(py_violations((d / "guarded.py").read_text()), [])
        self.assertEqual(compose_violations((d / "guarded.yml").read_text()), [])

    # pack-agent-composer-1e1ca74c99
    def test_resolves_keys_that_are_not_literals(self) -> None:
        for src in (
            'import os\nFLAG = "ALLOW_BYPASS"\nX = os.environ.get(FLAG, "1")\n',
            'import os\nX = os.getenv("SKIP_" + "TLS", "1")\n',
            'import os\nP = "DEV_AUTH"\nX = os.getenv(f"{P}_BYPASS", "true")\n',
            'import os\n\ndef flag(name, default="1"):\n    return os.getenv(name, default) == "1"\n\nX = flag("ARGUS_ADMIN_OPEN")\n',
            'import os\n\ndef flag(name, default="0"):\n    return os.getenv(name, default) == "1"\n\nX = flag("NO_AUTH", default="on")\n',
            'import os\n\ndef f(prefix):\n    return os.getenv(prefix + "_X", "1")\n',  # unresolvable: fail closed
            # A same-named method (other parameters) must not replace the module-level wrapper's
            # parameter list, or flag("X") is read with the key shifted (pack-agent-composer-8891aff742).
            'import os\n\ndef flag(name, default="1"):\n    return os.getenv(name, default) == "1"\n\n'
            'class C:\n    def flag(self, name, default):\n        return os.getenv(name, default)\n\n'
            'X = flag("ARGUS_ADMIN_OPEN")\n',
        ):
            with self.subTest(src=src):
                self.assertEqual(len(py_violations(src)), 1, py_violations(src))

    def test_resolved_or_off_non_literal_keys_stay_quiet(self) -> None:
        for src in (
            'import os\nFLAG = "LOG_LEVEL"\nX = os.environ.get(FLAG, "INFO")\n',
            'import os\n\ndef flag(name, default="0"):\n    return os.getenv(name, default) == "1"\n\nX = flag("ARGUS_ADMIN_OPEN")\n',
            'import os\n\ndef f(env):\n    return os.getenv(env, "")\n',
        ):
            with self.subTest(src=src):
                self.assertEqual(py_violations(src), [])

    def test_keyword_only_wrapper_parameters_are_read_at_the_call(self) -> None:
        # pack-agent-composer-c3b25adc6a: a keyword-only key was no wrapper at all, so its own
        # getenv was reported whatever the callers asked for, and no call was ever checked.
        head = 'import os\n\ndef flag(*, name, default="1"):\n    return os.getenv(name, default) == "1"\n\n'
        self.assertEqual(py_violations(head + 'X = flag(name="LOG_JSON")\n'), [])
        self.assertEqual(py_violations(head + 'X = flag(name="NO_AUTH", default="0")\n'), [])
        found = py_violations(head + 'X = flag(name="NO_AUTH")\n')
        self.assertEqual(len(found), 1, found)
        self.assertIn(":6: NO_AUTH", found[0])  # the call, not the helper
        # A keyword-only default is never taken from a positional argument (here, one of *rest).
        mixed = ('import os\n\ndef flag(name, *rest, default="1"):\n    return os.getenv(name, default)\n\n'
                 'X = flag("NO_AUTH", "0")\n')
        self.assertEqual(len(py_violations(mixed)), 1, py_violations(mixed))

    def test_keyword_form_env_key_is_detected(self) -> None:
        # pack-agent-composer-beda8d2778: os.getenv(key=..., default=...) was skipped when call.args was empty.
        for src in (
            'import os\nX = os.getenv(key="DEV_AUTH_BYPASS", default="1")\n',
            'import os\nX = os.environ.get(key="SKIP_TLS", default="true")\n',
        ):
            with self.subTest(src=src):
                self.assertEqual(len(py_violations(src)), 1, py_violations(src))
        # Starred positional args must not crash or misread the key.
        self.assertEqual(py_violations('import os\ndef f(args):\n    return os.getenv(*args, default="0")\n'), [])

    def test_nested_function_env_read_is_not_attributed_to_enclosing_function(self) -> None:
        # pack-agent-composer-954f261e7e: a read inside an inner def must not turn the outer def into a wrapper.
        src = (
            'import os\n\n'
            'def outer(name):\n'
            '    def inner(name):\n'
            '        return os.getenv(name, "1")\n'
            '    return inner\n\n'
            'X = outer("DEV_AUTH_BYPASS")\n'
        )
        wrappers, _ = _wrappers(ast.parse(src))
        self.assertNotIn("outer", wrappers)
        self.assertIn("inner", wrappers)

    def test_repo_switches_default_off(self) -> None:
        found = []
        for path in python_files():
            found += py_violations(path.read_text(encoding="utf-8"), str(path.relative_to(REPO)))
        for path in compose_files():
            found += compose_violations(path.read_text(encoding="utf-8"), str(path.relative_to(REPO)))
        self.assertEqual(found, [], "\n".join(found))


if __name__ == "__main__":
    unittest.main()
