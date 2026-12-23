"""SSRF class guard (ai-code-auditor pack-class-ssrf).

The repair loop is where request data names a server-side fetch target (``audit_api_url`` /
``audit_api_base``), and the GPU broker names the node every Ollama call of a lease goes to.
This file is the guard for that class:

* **Rule.** In ``app/repair/`` and ``app/routers/repair.py``, an outbound HTTP client is
  ``url_policy.audit_client`` (pinned, link-local refused at connect time). Any other client is
  allowed only with a ``# outbound: <reason>`` comment on the call's line or the line above,
  saying why its URL can't come from a request. "Any other client" is every way the stdlib and
  the usual libraries open a request: ``httpx`` (``AsyncClient``, ``Client``, ``get``…),
  ``urllib.request`` (``urlopen``, ``Request``, ``build_opener``), ``requests`` (``get``…,
  ``Session``), ``http.client`` (``HTTPConnection``, ``HTTPSConnection``) and ``aiohttp``
  (``ClientSession``, ``request``), however they are imported (``import urllib.request``,
  ``from urllib import request``, ``from requests import get``, an ``as`` alias, or a local name
  assigned one, ``fetch = httpx.get``, in the same or an enclosing function: ai-code-auditor#227;
  ``getattr(httpx, ...)``, a client passed as an argument, ``from httpx import *``). The rule is
  checked on positive and negative fixtures, then on the real tree, so a new unpinned client
  there fails CI.
* **Helpers.** ``AUDIT_API_ALLOWED_HOSTS`` has no wildcard (``*`` is ignored), and a broker's
  node URL must be a bare http(s) origin whose host isn't link-local
  (``gpu_lease.vet_node_url``).
"""

import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # rag-chat/
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ssrf_guard"
SCOPE = [ROOT / "app" / "repair", ROOT / "app" / "routers" / "repair.py"]
HELPER = ROOT / "app" / "repair" / "url_policy.py"  # audit_client itself builds the one plain client

_HTTP_VERBS = {"get", "post", "put", "patch", "delete", "head", "options", "request"}
# Fully qualified callables that open an outbound request (or build the client that does).
OUTBOUND = (
    {f"httpx.{a}" for a in _HTTP_VERBS | {"AsyncClient", "Client", "stream"}}
    | {f"urllib.request.{a}" for a in ("urlopen", "Request", "build_opener")}
    | {f"requests.{a}" for a in _HTTP_VERBS | {"Session", "session"}}
    | {f"requests.api.{a}" for a in _HTTP_VERBS}
    | {f"http.client.{a}" for a in ("HTTPConnection", "HTTPSConnection")}
    | {f"aiohttp.{a}" for a in ("ClientSession", "request")}
)
_MARKER = re.compile(r"#\s*outbound:\s*(.*)$")
MIN_REASON = 10


def _marked(lines: list[str], lineno: int, end_lineno: int | None = None) -> bool:
    # the line above, then every line the call spans (a marker may sit on any of them)
    for i in range(lineno - 2, (end_lineno or lineno)):
        if 0 <= i < len(lines):
            m = _MARKER.search(lines[i])
            if m and len(m.group(1).strip()) >= MIN_REASON:
                return True
    return False


def _bindings(tree: ast.AST) -> dict[str, str]:
    """Local name -> the fully qualified module or object it is bound to by an import."""
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:  # `import urllib.request as ur` binds ur to urllib.request
                    out[alias.asname] = alias.name
                else:  # `import urllib.request` binds urllib
                    top = alias.name.split(".", 1)[0]
                    out[top] = top
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                out[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return out


def _dotted(node: ast.AST) -> list[str] | None:
    """``a.b.c`` as ``["a", "b", "c"]``, or None when it isn't a plain dotted name."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return [node.id, *reversed(parts)]


def qualified_call(func: ast.AST, bindings: dict[str, str]) -> str | None:
    """The fully qualified name *func* refers to through the file's imports, if it does."""
    parts = _dotted(func)
    if not parts or parts[0] not in bindings:
        return None
    return ".".join([bindings[parts[0]], *parts[1:]])


_SCOPES = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _own_nodes(scope: ast.AST):
    """Every node in *scope* except those inside a nested function or class (their own scope)."""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        n = stack.pop()
        yield n
        if not isinstance(n, _SCOPES):
            stack.extend(ast.iter_child_nodes(n))


def _local_aliases(scope: ast.AST, bindings: dict[str, str]) -> dict[str, str]:
    """*bindings* plus the names *scope* assigns an imported module or callable (``fetch = httpx.get``)."""
    out = dict(bindings)
    for _ in range(3):  # `a = httpx.get; b = a` (a few hops is plenty)
        for n in _own_nodes(scope):
            if (isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                    and (target := qualified_call(n.value, out))):
                out[n.targets[0].id] = target
    return out


_OUTBOUND_MODULES = {name.rsplit(".", 1)[0] for name in OUTBOUND}


def _outbound_use(node: ast.Call, bindings: dict[str, str]) -> bool:
    """*node* opens a request: it calls an outbound callable, passes one along as an argument
    (``run(httpx.get, url)``), or looks one up by name on an outbound module (``getattr``)."""
    if qualified_call(node.func, bindings) in OUTBOUND:
        return True
    args = [*node.args, *(k.value for k in node.keywords)]
    if any(qualified_call(a, bindings) in OUTBOUND for a in args):
        return True
    if isinstance(node.func, ast.Name) and node.func.id == "getattr" and node.args:
        module = qualified_call(node.args[0], bindings)
        if module in _OUTBOUND_MODULES:
            # any name on an outbound module could be a client (OUTBOUND doesn't list every
            # callable there, e.g. urllib.request.urlretrieve): fail closed, literal or not
            return True
    return False


def unguarded_clients(path: Path) -> list[str]:
    """``file:line`` of every unmarked outbound HTTP call in *path*."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    lines = source.splitlines()
    hits = []
    for node in ast.walk(tree):  # `from httpx import *` binds names the scan can't see
        if (isinstance(node, ast.ImportFrom) and node.module in _OUTBOUND_MODULES
                and any(a.name == "*" for a in node.names)):
            hits.append(f"{path.name}:{node.lineno}")

    def visit(scope: ast.AST, inherited: dict[str, str]) -> None:
        bindings = _local_aliases(scope, inherited)
        for node in _own_nodes(scope):
            if (isinstance(node, ast.Call) and _outbound_use(node, bindings)
                    and not _marked(lines, node.lineno, node.end_lineno)):
                hits.append(f"{path.name}:{node.lineno}")
            if isinstance(node, _SCOPES):
                # A nested function sees its enclosing functions' names; a class body's
                # names are not visible to the methods inside it.
                visit(node, inherited if isinstance(scope, ast.ClassDef) else bindings)

    visit(tree, _bindings(tree))
    return sorted(hits, key=lambda h: int(h.rsplit(":", 1)[1]))


def _scope_files() -> list[Path]:
    out = []
    for p in SCOPE:
        out += sorted(p.rglob("*.py")) if p.is_dir() else [p]
    return [p for p in out if p.resolve() != HELPER.resolve()]


class RuleTests(unittest.TestCase):
    def test_fires_on_the_positive_fixture(self) -> None:
        hits = unguarded_clients(FIXTURES / "unguarded.py")
        # httpx: AsyncClient, imported AsyncClient, httpx.get, reason-less marker; then urlopen,
        # urllib Request, requests.get, requests Session, http.client, aiohttp; a local name for httpx.get
        self.assertEqual(len(hits), 11, hits)

    def hits_in(self, src: str) -> list[str]:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "case.py"
            path.write_text(src, encoding="utf-8")
            return unguarded_clients(path)

    def test_fires_on_an_aliased_module_import(self) -> None:
        src = "import httpx as hx\n\nasync def f(url):\n    async with hx.AsyncClient() as c:\n        return await c.get(url)\n"
        self.assertEqual(self.hits_in(src), ["case.py:4"])

    def test_fires_on_stdlib_and_other_clients_however_imported(self) -> None:
        for src in (
            "import urllib.request\n\ndef f(p):\n    with urllib.request.urlopen(p['url'], timeout=10) as r:\n        return r.read()\n",
            "import urllib.request as ur\n\ndef f(p):\n    with ur.urlopen(p['url']) as r:\n        return r.read()\n",
            "from urllib.request import urlopen\n\ndef f(p):\n    with urlopen(p['url']) as r:\n        return r.read()\n",
            "from urllib import request\n\ndef f(p):\n    with request.urlopen(p['url']) as r:\n        return r.read()\n",
            "import requests as rq\n\ndef f(p):\n    return [rq.post(p['url'])]\n",
            "from http import client\n\ndef f(p):\n    return [client.HTTPConnection(p['host'])]\n",
        ):
            self.assertEqual(len(self.hits_in(src)), 1, src)

    def test_fires_through_a_local_name_for_the_client(self) -> None:
        # ai-code-auditor#227: the seeded dodge `ssrf_httpx_indirect`
        for src in (
            "import httpx\n\ndef f(p):\n    fetch = httpx.get\n    return fetch(p['url'])\n",
            "import httpx\n\ndef f(p):\n    h = httpx\n    return h.get(p['url'])\n",
            "import requests\n\ndef f(p):\n    a = requests.post\n    b = a\n    return b(p['url'])\n",
            "import httpx\n\nfetch = httpx.get\n\ndef f(p):\n    return fetch(p['url'])\n",
        ):
            self.assertEqual(len(self.hits_in(src)), 1, src)

    def test_fires_through_a_name_bound_in_an_enclosing_function(self) -> None:
        src = ("import httpx\n\ndef outer(p):\n    get = httpx.get\n\n"
               "    def inner():\n        return get(p['url'])\n    return inner\n")
        self.assertEqual(self.hits_in(src), ["case.py:7"])

    def test_class_body_names_do_not_reach_methods(self) -> None:
        src = ("import httpx\n\nclass C:\n    get = httpx.get\n\n"
               "    def m(self, get, p):\n        return get(p['url'])\n")
        self.assertEqual(self.hits_in(src), [])

    def test_fires_on_indirect_references(self) -> None:
        for src in (
            "import httpx\n\ndef f(p):\n    return getattr(httpx, 'post')(p['url'])\n",
            "import httpx\n\ndef f(p, verb):\n    return getattr(httpx, verb)(p['url'])\n",
            "import httpx\n\ndef f(run, p):\n    return run(httpx.get, p['url'])\n",
            "from httpx import *\n",
        ):
            self.assertEqual(len(self.hits_in(src)), 1, src)
        # any name on an outbound module fails closed; a reasoned marker is the way past it
        self.assertEqual(self.hits_in("import httpx\n\ndef f(r):\n    return getattr(httpx, 'Timeout')(5)\n"),
                         ["case.py:4"])
        self.assertEqual(self.hits_in(
            "import httpx\n\ndef f(r):\n"
            "    # outbound: Timeout is a plain config value, no request\n"
            "    return getattr(httpx, 'Timeout')(5)\n"), [])

    def test_a_literal_getattr_of_an_unlisted_outbound_name_fires(self) -> None:
        # pack-agent-composer-ba8a837f06: `urlretrieve` opens a request but isn't in OUTBOUND,
        # so a literal getattr name must not be trusted against that list
        src = ("import urllib.request\n\ndef f(p):\n"
               "    return getattr(urllib.request, 'urlretrieve')(p['url'])\n")
        self.assertEqual(self.hits_in(src), ["case.py:4"])

    def test_a_marker_anywhere_in_a_multiline_call_counts(self) -> None:
        src = ("import httpx\n\ndef f():\n    return httpx.AsyncClient(\n"
               "        base_url=OLLAMA_URL,  # outbound: OLLAMA_URL is operator config\n    )\n")
        self.assertEqual(self.hits_in(src), [])

    def test_a_local_name_in_one_function_does_not_bind_another(self) -> None:
        src = ("import httpx\n\ndef a(p):\n    fetch = httpx.get\n    return fetch\n\n"
               "def b(fetch, p):\n    return fetch(p['url'])\n")
        self.assertEqual(self.hits_in(src), [])

    def test_a_reasoned_marker_or_a_non_request_call_is_quiet(self) -> None:
        self.assertEqual(self.hits_in(
            "import urllib.request\n\ndef f():\n    # outbound: OLLAMA_URL is operator config\n"
            "    return urllib.request.urlopen(OLLAMA_URL)\n"), [])
        self.assertEqual(self.hits_in("import urllib.parse\n\ndef f(u):\n    return urllib.parse.urlsplit(u)\n"), [])

    def test_silent_on_the_negative_fixture(self) -> None:
        self.assertEqual(unguarded_clients(FIXTURES / "guarded.py"), [])

    def test_repair_code_has_no_unguarded_client(self) -> None:
        files = _scope_files()
        self.assertGreater(len(files), 3, "the rule's scope moved: update SCOPE")
        hits = [h for p in files for h in unguarded_clients(p)]
        self.assertEqual(hits, [], "use url_policy.audit_client, or add '# outbound: <why the URL is config>'")


class AllowlistTests(unittest.TestCase):
    def check(self, url, allowlist):
        from app.repair.url_policy import check_audit_url
        return check_audit_url(url, "audit_api_url", allowlist=allowlist, configured=())

    def test_wildcard_allows_nothing(self) -> None:
        for allowlist in ("*", " * ", "*:8765", "audit.lan,*"):
            self.assertIn("not allowed", self.check("http://127.0.0.1:6379", allowlist) or "", allowlist)
            self.assertIn("not allowed", self.check("http://192.168.200.20:8765", allowlist) or "", allowlist)

    def test_named_hosts_still_work_beside_a_wildcard(self) -> None:
        self.assertIsNone(self.check("http://audit.lan:8765", "audit.lan,*"))


class BrokerNodeUrlTests(unittest.TestCase):
    def vet(self, url):
        from app.gpu_lease import vet_node_url
        return vet_node_url(url)

    def test_bare_origins_pass(self) -> None:
        import socket
        from unittest.mock import patch

        def dns(host, port, *a, **kw):
            assert host == "jarrah", host
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.200.109", port))]

        with patch.object(socket, "getaddrinfo", dns):  # http is pinned to the vetted address
            self.assertEqual(self.vet("http://jarrah:11434/"), "http://192.168.200.109:11434")
        self.assertEqual(self.vet("https://192.168.200.109:11434"), "https://192.168.200.109:11434")

    def test_link_local_is_refused_in_any_form(self) -> None:
        from app.gpu_lease import OllamaLeaseUnavailable
        for url in ("http://169.254.169.254", "http://2852039166:11434", "http://0xA9FEA9FE/",
                    "http://[::ffff:169.254.169.254]:11434", "http://[fe80::1]:11434", "http://169.254.169.254.:80"):
            with self.assertRaises(OllamaLeaseUnavailable, msg=url):
                self.vet(url)

    def test_paths_credentials_and_other_schemes_are_refused(self) -> None:
        import socket
        from unittest.mock import patch

        from app.gpu_lease import OllamaLeaseUnavailable

        def dns(host, port, *a, **kw):  # every name resolves: each refusal is the URL shape's
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.200.109", port))]

        with patch.object(socket, "getaddrinfo", dns):
            for url in ("http://jarrah:11434/api/../admin", "http://user:pw@jarrah:11434", "http://jarrah:11434?x=1",
                        "file:///etc/passwd", "gopher://jarrah:70", "http://", "http://jarrah:99999", ""):
                with self.assertRaises(OllamaLeaseUnavailable, msg=url) as caught:
                    self.vet(url)
                self.assertIn("unusable node URL", str(caught.exception), url)


if __name__ == "__main__":
    unittest.main()
