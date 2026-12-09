"""Fail-open class guard (ai-code-auditor pack-class-fail-open). Stdlib only:

    python3 -m unittest discover -s scripts/tests

A switch that turns a security check off must be off unless someone sets it. If the variable
is missing (a fresh ``.env``, a renamed key, a compose file without it), the check has to stay on.

* **Python**: ``os.getenv(NAME, default)`` / ``os.environ.get(NAME, default)`` where *NAME* is a
  bypass switch (``BYPASS``, ``INSECURE``, ``…_OPEN``, ``ALLOW_ANON``, ``ALLOW_PLAINTEXT``,
  ``DISABLE_AUTH``, ``NO_AUTH``, ``SKIP_VERIFY``/``SKIP_AUTH``/``SKIP_TLS``) and the default is
  truthy. The default must be ``""``, ``"0"``, ``"false"``, ``"no"``, ``"off"`` or ``None``.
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


def py_violations(source: str, name: str = "<src>") -> list[str]:
    lines = source.splitlines()
    out = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and ast.unparse(node.func) in _ENV_GET and node.args):
            continue
        defaults = node.args[1:2] + [kw.value for kw in node.keywords if kw.arg == "default"]
        if not defaults:
            continue
        key, default = node.args[0], defaults[0]
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str) and _BYPASS.search(key.value)):
            continue
        on = not (isinstance(default, ast.Constant) and (default.value is None or str(default.value).strip().lower() in _OFF))
        if on and not _MARK.search(lines[node.lineno - 1]):
            out.append(f"{name}:{node.lineno}: {key.value} defaults to {ast.unparse(default)} (must default off)")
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

    def test_repo_switches_default_off(self) -> None:
        found = []
        for path in python_files():
            found += py_violations(path.read_text(encoding="utf-8"), str(path.relative_to(REPO)))
        for path in compose_files():
            found += compose_violations(path.read_text(encoding="utf-8"), path.name)
        self.assertEqual(found, [], "\n".join(found))


if __name__ == "__main__":
    unittest.main()
