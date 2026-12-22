"""Secret-exposure class guard (ai-code-auditor pack-class-secret-exposure). Stdlib only:

    python3 -m unittest discover -s scripts/tests

A secret must never have a working default: a default anyone can read in the repo (or guess,
like ``minioadmin``) is a credential that ships with every deployment that forgets to set it.

* **Python**: ``os.getenv(NAME, default)`` / ``os.environ.get(NAME, default)`` where *NAME* names a
  secret (``SECRET``, ``TOKEN``, ``PASSWORD``, ``API_KEY``, ``ACCESS_KEY``, ``PRIVATE_KEY``,
  ``CREDENTIAL``) and the default is a non-empty string. Default to ``""``/``None`` and refuse to
  start (or disable the feature) when it is unset. Names that only describe a secret's settings
  (``…_TTL``, ``…_PREFIX``, ``…_LEN``, ``…_FILE``, ``…_URL``, ``…_HEADER``) are not secrets.
* **Compose**: ``${NAME:-value}`` / ``${NAME-value}`` with a non-empty value for such a name. Use
  ``${NAME:?message}`` or an empty default.

This covers the "defaulted" part of the class; secrets sent, logged or stored elsewhere are other
packs. A deliberate default is marked ``# secret-default: <why it is not a credential>``. It fires
on ``fixtures/secret_default_guard/unguarded.*``, stays quiet on ``guarded.*``, and finds nothing
in the repo.
"""

import ast
import re
import unittest

from _guard_scan import FIXTURES, MIN_REASON, REPO, compose_files, python_files

_SECRET = re.compile(
    r"SECRET|TOKEN|PASSWORD|PASSWD|(?:API|ACCESS|PRIVATE|SIGNING|HMAC|WEBHOOK|ENCRYPTION|PEPPER|SALT)_?KEY|CREDENTIAL",
    re.I,
)
_NOT_SECRET = re.compile(r"_(TTL|TTL_S|PREFIX|LEN|LENGTH|FILE|PATH|URL|HEADER|NAME|ID|BYTES|TIMEOUT|EXPIRY|EXPIRES)(_S)?$", re.I)
_ENV_GET = {"os.getenv", "os.environ.get", "getenv", "environ.get"}
_COMPOSE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):?-([^}]*)\}")
_MARK = re.compile(rf"#\s*secret-default:\s*\S.{{{MIN_REASON - 1},}}")


def _is_secret(name: str) -> bool:
    return bool(_SECRET.search(name)) and not _NOT_SECRET.search(name)


def _arg(call: ast.Call, pos: int, keyword: str) -> ast.AST | None:
    """The call's argument at *pos*, else the one passed as *keyword* (``default="x"``)."""
    if len(call.args) > pos:
        return call.args[pos]
    return next((k.value for k in call.keywords if k.arg == keyword), None)


def py_violations(source: str, name: str = "<src>") -> list[str]:
    lines = source.splitlines()
    out = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and ast.unparse(node.func) in _ENV_GET):
            continue
        key, default = _arg(node, 0, "key"), _arg(node, 1, "default")
        if key is None or default is None:
            continue
        if (isinstance(key, ast.Constant) and isinstance(key.value, str) and _is_secret(key.value)
                and isinstance(default, ast.Constant) and isinstance(default.value, str) and default.value.strip()
                # Any line of the call may carry the marker: a multi-line call puts it on the default's
                # line, not the first (5e7cd340f2).
                and not any(_MARK.search(line) for line in lines[node.lineno - 1:node.end_lineno])):
            out.append(f"{name}:{node.lineno}: {key.value} defaults to a literal")
    return out


def compose_violations(text: str, name: str = "<compose>") -> list[str]:
    out = []
    for no, line in enumerate(text.splitlines(), 1):
        for var, value in _COMPOSE.findall(line):
            if _is_secret(var) and value.strip() and not _MARK.search(line):
                out.append(f"{name}:{no}: {var} defaults to a literal")
    return out


class SecretDefaultGuardTests(unittest.TestCase):
    def test_fires_on_the_unguarded_fixtures(self) -> None:
        d = FIXTURES / "secret_default_guard"
        self.assertEqual(len(py_violations((d / "unguarded.py").read_text())), 2)
        self.assertEqual(len(compose_violations((d / "unguarded.yml").read_text())), 2)

    def test_silent_on_the_guarded_fixtures(self) -> None:
        d = FIXTURES / "secret_default_guard"
        self.assertEqual(py_violations((d / "guarded.py").read_text()), [])
        self.assertEqual(compose_violations((d / "guarded.yml").read_text()), [])

    def test_a_default_passed_by_keyword_counts(self) -> None:
        for read in ('os.getenv("API_SECRET", default="changeme")', 'os.environ.get("HMAC_TOKEN", default="dev")',
                     'os.getenv(key="DB_PASSWORD", default="ragchat")'):
            with self.subTest(read=read):
                self.assertEqual(len(py_violations(f"import os\nX = {read}\n")), 1)
        self.assertEqual(py_violations('import os\nX = os.getenv("API_SECRET", default="")\n'), [])

    def test_signing_hmac_and_encryption_key_names_are_flagged(self) -> None:
        # pack-agent-composer-8fa2116f82: signing/HMAC/encryption/pepper key names must not default to literals.
        for var in ("INGEST_HMAC_KEY", "SIGNING_KEY", "WEBHOOK_KEY", "ENCRYPTION_KEY", "PEPPER_KEY"):
            with self.subTest(var=var):
                self.assertEqual(len(py_violations(f'import os\nX = os.getenv("{var}", "dev-key")\n')), 1)
                self.assertEqual(len(compose_violations(f"  - {var}=${{{var}:-dev-key}}\n")), 1)

    def test_the_marker_counts_on_any_line_of_the_call(self) -> None:
        # pack-agent-composer-5e7cd340f2: only the call's first line was searched.
        marked = ('import os\nX = os.environ.get(\n    "API_KEY",\n'
                  '    "dev-secret",  # secret-default: local fixture only, never deployed\n)\n')
        self.assertEqual(py_violations(marked), [])
        self.assertEqual(len(py_violations(marked.replace("# secret-default:", "#"))), 1)

    def test_repo_has_no_defaulted_secret(self) -> None:
        found = []
        for path in python_files():
            found += py_violations(path.read_text(encoding="utf-8"), str(path.relative_to(REPO)))
        for path in compose_files():
            found += compose_violations(path.read_text(encoding="utf-8"), str(path.relative_to(REPO)))
        self.assertEqual(found, [], "\n".join(found))


if __name__ == "__main__":
    unittest.main()
