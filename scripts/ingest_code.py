"""Ingest a repo's source files into the code collection (QDRANT_COLLECTION_CODE) via signed /ingest.

    python3 scripts/ingest_code.py rag-chat/app rag-ingest/app
    python3 scripts/ingest_code.py --root /home/smk/voluptas --repo voluptas src

Each file is sent as a ``kind: code`` doc with ``repo``, repo-relative ``path`` and the
checkout's ``commit_sha``; rag-ingest splits it per function/class (tree-sitter) and embeds
it with Infinity. Docs are identified by repo+path, so re-running replaces a file's old
chunks instead of duplicating them (files deleted from the repo are not retired: use
``POST /delete`` with ``kind: code``, ``repo`` and ``paths``).

Env: INGEST_URL (base URL, default http://127.0.0.1:9050) and INGEST_SHARED_SECRET (else
read from <agent-composer>/.env). Stdlib only. Plain http to a host that isn't loopback is
allowed (rag-ingest itself serves only http on the LAN) but warned about: the files cross the
network in clear. The signature can't be replayed (rag-ingest claims each nonce once).
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
DEFAULT_EXTS = ".py,.js,.ts,.tsx,.go,.rs"
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}


# rag-ingest refuses to start with a shorter secret (MIN_SECRET_LEN in rag-ingest/app/main.py).
MIN_SECRET_LEN = 16


def _dotenv_value(raw: str) -> str:
    """A .env value as compose reads it: trimmed, then one matching pair of quotes removed
    (a quote that is part of the secret is kept)."""
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
        return raw[1:-1]
    return raw


def shared_secret() -> str:
    """The signing key from the environment, else the repo's .env. Exits when it is empty,
    blank or shorter than rag-ingest accepts: an HMAC keyed with a guessable value can be forged."""
    secret = os.environ.get("INGEST_SHARED_SECRET", "").strip()
    env = HERE / ".env"
    if not secret and env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            if line.startswith("INGEST_SHARED_SECRET="):
                secret = _dotenv_value(line.split("=", 1)[1])
    if not secret.strip():
        sys.exit("INGEST_SHARED_SECRET is not set (env or .env)")
    if len(secret.strip()) < MIN_SECRET_LEN:
        sys.exit(f"INGEST_SHARED_SECRET must be at least {MIN_SECRET_LEN} characters")
    return secret


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """A redirect is an error: urllib copies X-Timestamp/X-Nonce/X-Signature onto the redirected
    request, to any host, and a signed POST can't survive one anyway (a 301-303 becomes a
    body-less GET, a 307/308 POST is refused)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"refused a redirect to {newurl}", headers, fp)


def _http_opener() -> urllib.request.OpenerDirector:
    """urlopen's opener without the file:, ftp: and data: handlers, and with no redirects, so the
    signed request goes only to the configured URL."""
    opener = urllib.request.OpenerDirector()
    proxies = {k: v for k, v in urllib.request.getproxies().items() if k in ("http", "https")}
    for handler in (
        urllib.request.ProxyHandler(proxies), urllib.request.UnknownHandler(),
        urllib.request.HTTPHandler(), urllib.request.HTTPSHandler(),
        urllib.request.HTTPDefaultErrorHandler(), _NoRedirects(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(handler)
    return opener


def post(url: str, secret: str, payload: dict) -> tuple[int, object]:
    """Sign as rag-ingest expects: HMAC-SHA256(sha256(secret), "{ts}.{nonce}.{sha256(body)}")."""
    body = json.dumps(payload).encode()
    ts, nonce = str(int(time.time())), secrets.token_hex(16)
    msg = f"{ts}.{nonce}.{hashlib.sha256(body).hexdigest()}".encode()
    sig = hmac.new(hashlib.sha256(secret.encode()).digest(), msg, hashlib.sha256).hexdigest()
    endpoint = f"{url}/ingest"
    if urllib.parse.urlsplit(endpoint).scheme not in ("http", "https"):
        raise ValueError(f"not an http(s) URL: {url!r}")
    req = urllib.request.Request(endpoint, data=body, headers={
        "Content-Type": "application/json", "X-Timestamp": ts, "X-Nonce": nonce, "X-Signature": sig})
    try:
        with _http_opener().open(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:400]


def source_files(root: Path, dirs: list[str], exts: set[str]) -> list[Path]:
    """Matching files under ``root / d`` for each ``d``. Raises ValueError for a ``d`` that
    resolves outside ``root`` (its files would have no repo-relative path)."""
    root = root.resolve()
    out = []
    for d in dirs:
        base = (root / d).resolve()
        if not base.is_relative_to(root):
            raise ValueError(f"{d!r} resolves to {base}, outside --root {root}")
        candidates = [base] if base.is_file() else base.rglob("*")
        for p in candidates:
            if p.is_file() and p.suffix in exts and p.stat().st_size > 0 \
                    and not SKIP_DIRS.intersection(p.relative_to(root).parts):
                out.append(p)
    return sorted(set(out))


def parse_exts(spec: str) -> set[str]:
    """``"py, .md"`` -> ``{".py", ".md"}`` (entries are stripped before the dot is added)."""
    return {s if s.startswith(".") else f".{s}" for s in (e.strip() for e in spec.split(",")) if s}


def http_url(value: str) -> str:
    """--url must be http(s): urllib would also open file:// and other schemes."""
    if urllib.parse.urlsplit(value).scheme not in ("http", "https"):
        raise argparse.ArgumentTypeError(f"not an http(s) URL: {value!r}")
    return value


def plaintext_remote(url: str) -> bool:
    """*url* is plain http to a host that isn't loopback: the request body is readable in transit."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "http":
        return False
    host = (parts.hostname or "").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        return not ipaddress.ip_address(host).is_loopback
    except ValueError:
        return True


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


GIT_TIMEOUT_S = 10


def _git_head_sha(root: Path, timeout: float = GIT_TIMEOUT_S) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            timeout=timeout,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dirs", nargs="*", default=["."], help="dirs/files under --root to ingest (default: all)")
    ap.add_argument("--root", default=str(HERE), help="repo checkout (default: this repo)")
    ap.add_argument("--repo", help="repo name stored on each chunk (default: --root's dir name)")
    ap.add_argument("--source", help="source stored on each chunk (default: --repo)")
    ap.add_argument("--exts", default=DEFAULT_EXTS, help=f"comma-separated suffixes (default {DEFAULT_EXTS})")
    ap.add_argument("--batch", type=positive_int, default=8, help="files per request")
    ap.add_argument("--url", type=http_url, default=os.environ.get("INGEST_URL", "http://127.0.0.1:9050"))
    ap.add_argument("--dry-run", action="store_true", help="list the files, send nothing")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    repo = args.repo or root.name
    exts = parse_exts(args.exts)
    try:
        files = source_files(root, args.dirs, exts)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    if not files:
        print("no matching files", file=sys.stderr)
        return 1
    if args.dry_run:
        print("\n".join(str(p.relative_to(root)) for p in files))
        print(f"{len(files)} files", file=sys.stderr)
        return 0

    sha = _git_head_sha(root)
    secret, url = shared_secret(), args.url.rstrip("/")
    if plaintext_remote(url):
        print(f"warning: {url} is plain http to a non-loopback host: the files are sent unencrypted "
              "(use https, e.g. through the Cloudflare tunnel, off a trusted LAN)", file=sys.stderr)
    chunks = 0
    for i in range(0, len(files), args.batch):
        batch = files[i:i + args.batch]
        docs = [{"kind": "code", "repo": repo, "path": str(p.relative_to(root)), "text": p.read_text(errors="replace"),
                 **({"commit_sha": sha} if sha else {})} for p in batch]
        status, res = post(url, secret, {"docs": docs, "source": args.source or repo, "tags": [f"repo:{repo}"]})
        if status != 200 or not isinstance(res, dict):
            print(f"HTTP {status} on {docs[0]['path']}..: {res}", file=sys.stderr)
            return 1
        chunks += res.get("upserted", 0)
        print(json.dumps({"files": [d["path"] for d in docs], "upserted": res.get("upserted"),
                          "pruned": res.get("pruned"), "collection": res.get("collection")}), flush=True)
    print(json.dumps({"repo": repo, "files": len(files), "chunks": chunks, "commit_sha": sha}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
