#!/usr/bin/env python3
"""Download a pinned set of open-weight models into a local archive.

The catalog is scripts/model_archive_catalog.json (checked 2026-12-10).
Listing never downloads. Downloading the practical tier is the workstation
set (voice, image, video, embeddings). Server and flagship tiers are the
large text and video checkpoints and need --allow-large.

    python3 scripts/archive_models.py
    python3 scripts/archive_models.py --download --tier practical
    python3 scripts/archive_models.py --download --tier server --allow-large
    python3 scripts/archive_models.py --download --tier flagship --allow-large
    python3 scripts/archive_models.py --download --repo Qwen/Qwen3-ASR-1.7B
    python3 scripts/archive_models.py --vram 24
    python3 scripts/archive_models.py --download --vram 24 --tier practical

`vram_gb` in the catalog is GPU memory for the runnable weights, before KV
cache. It is not the download size. `--vram` keeps models at or under that
many GB and names any repo that has no figure. `--vram auto` reads the
largest GPU from nvidia-smi.

Weights go to $MODEL_ARCHIVE_DIR or ~/model-archive, never into this repo,
unless you pass --allow-inside-repo. Needs huggingface_hub, or the hf /
huggingface-cli commands. HF_TOKEN is read from the environment for gated
repos and is never printed.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parent / "model_archive_catalog.json"
TIERS = ("practical", "server", "flagship")
CATEGORIES = ("text", "voice", "image", "video", "embed")
LARGE_TIERS = frozenset({"server", "flagship"})
_REQUIRED = ("repo", "category", "tier", "license", "why")
# Hugging Face id characters. No leading "-": the id is an argument of the hf CLI.
_REPO_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*/[A-Za-z0-9._-]+")


def load_catalog(path: Path = CATALOG_PATH) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError(f"{path} has no models")
    seen: set[str] = set()
    for model in models:
        validate_model(model)
        if model["repo"] in seen:
            raise ValueError(f"duplicate repo {model['repo']}")
        seen.add(model["repo"])
    return models


def validate_model(model: dict) -> None:
    missing = [key for key in _REQUIRED if not model.get(key)]
    if missing:
        raise ValueError(f"model missing {missing}: {model!r}")
    repo_parts(model["repo"])
    if model["tier"] not in TIERS:
        raise ValueError(f"{model['repo']}: tier {model['tier']!r} not in {TIERS}")
    if model["category"] not in CATEGORIES:
        raise ValueError(f"{model['repo']}: category {model['category']!r}")
    if "vram_gb" in model and _optional_number(model.get("vram_gb")) is None:
        raise ValueError(f"{model['repo']}: vram_gb must be a number of GB >= 0")


def repo_parts(repo: str) -> tuple[str, str]:
    parts = repo.split("/")
    if not _REPO_RE.fullmatch(repo) or any(part in {".", ".."} for part in parts):
        raise ValueError(f"repo must be org/name, got {repo!r}")
    return parts[0], parts[1]


def select_models(
    models: list[dict],
    *,
    tiers: set[str] | None = None,
    categories: set[str] | None = None,
    repos: set[str] | None = None,
) -> list[dict]:
    chosen = []
    for model in models:
        if tiers is not None and model["tier"] not in tiers:
            continue
        if categories is not None and model["category"] not in categories:
            continue
        if repos is not None and model["repo"] not in repos:
            continue
        chosen.append(model)
    return chosen


def _optional_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None
    return number


def partition_vram(
    models: list[dict], max_vram: float
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split into models that fit, models with no vram_gb, and models over max_vram."""
    kept: list[dict] = []
    unknown: list[dict] = []
    over_budget: list[dict] = []
    for model in models:
        vram = _optional_number(model.get("vram_gb"))
        if vram is None:
            unknown.append(model)
        elif vram <= max_vram:
            kept.append(model)
        else:
            over_budget.append(model)
    return kept, unknown, over_budget


def disk_gib(models: list[dict]) -> tuple[float, list[str]]:
    total = 0.0
    missing: list[str] = []
    for model in models:
        size = _optional_number(model.get("size_gib"))
        if size is None:
            missing.append(model["repo"])
        else:
            total += size
    return total, missing


def detect_vram_gb() -> float | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    totals = []
    for line in out.splitlines():
        piece = line.strip().split(",")[0].strip()
        if not piece:
            continue
        try:
            val = float(piece)
        except ValueError:
            continue
        if math.isfinite(val) and val > 0:
            totals.append(val)
    if not totals:
        return None
    return max(totals) / 1024.0


def model_dir(dest: Path, model: dict) -> Path:
    org, name = repo_parts(model["repo"])
    return dest / model["category"] / org / name


def git_root(start: Path) -> Path | None:
    start = start.resolve()  # a relative path's parents stop at "."
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def dest_inside_repo(dest: Path, root: Path) -> bool:
    try:
        dest.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def default_dest() -> Path:
    env = os.environ.get("MODEL_ARCHIVE_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / "model-archive"


_DOTENV_KEYS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "MODEL_ARCHIVE_DIR")


def load_dotenv(path: Path) -> list[str]:
    """Copy a few keys from a .env file when the environment does not already set them.

    Existing environment variables win. Values are never returned.
    """
    if not path.is_file():
        return []
    applied: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in _DOTENV_KEYS or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] in {'"', "'"}:
            quote = value[0]
            close = value.find(quote, 1)
            if close != -1:
                trailing = value[close + 1 :].strip()
                if not trailing or trailing.startswith("#"):
                    value = value[1:close]
                else:
                    comment = re.search(r"\s+#", value)
                    if comment:
                        value = value[: comment.start()].rstrip()
            else:
                comment = re.search(r"\s+#", value)
                if comment:
                    value = value[: comment.start()].rstrip()
        else:
            # Unquoted values treat whitespace + '#' as an inline comment; '#' inside
            # quotes stays part of the value (pack-agent-composer-facf1229a0).
            comment = re.search(r"\s+#", value)
            if comment:
                value = value[: comment.start()].rstrip()
        if not value:
            continue
        os.environ[key] = value
        applied.append(key)
    return applied


def load_repo_dotenv() -> list[str]:
    applied: list[str] = []
    seen: set[str] = set()
    candidates = [Path.cwd() / ".env"]
    root = git_root(Path(__file__).resolve())
    if root is not None:
        candidates.append(root / ".env")
    for path in candidates:
        for key in load_dotenv(path):
            if key not in seen:
                seen.add(key)
                applied.append(key)
    return applied


def downloader() -> str:
    if importlib.util.find_spec("huggingface_hub") is not None:
        return "huggingface_hub"
    if shutil.which("hf"):
        return "hf"
    if shutil.which("huggingface-cli"):
        return "huggingface-cli"
    return ""


def _split_csv(values: list[str] | None, allowed: tuple[str, ...], flag: str) -> set[str] | None:
    if not values:
        return None
    chosen: set[str] = set()
    for raw in values:
        for piece in raw.split(","):
            piece = piece.strip()
            if not piece:
                continue
            if piece not in allowed:
                raise SystemExit(f"{flag} must be one of {', '.join(allowed)}; got {piece!r}")
            chosen.add(piece)
    if not chosen:  # given but blank ("--tier ,"): never read as "no filter"
        raise SystemExit(f"{flag} must be one of {', '.join(allowed)}; got nothing")
    return chosen


def _print_catalog(models: list[dict]) -> None:
    current = ""
    for model in models:
        if model["category"] != current:
            current = model["category"]
            print(f"\n{current}")
        size = _optional_number(model.get("size_gib"))
        vram = _optional_number(model.get("vram_gb"))
        size_note = f"  disk {size:g} GiB" if size is not None else ""
        vram_note = f"  vram {vram:g} GB" if vram is not None else "  vram ?"
        print(f"  [{model['tier']}] {model['repo']}{size_note}{vram_note}")
        print(f"         {model['why']}")
        print(f"         license: {model['license']}")


def _print_disk(models: list[dict]) -> None:
    print("\nDisk (Hub repo size; repos with no measured size are extra):")
    grand = 0.0
    missing_n = 0
    shown = 0
    for tier in TIERS:
        group = [model for model in models if model["tier"] == tier]
        if not group:
            continue
        total, missing = disk_gib(group)
        grand += total
        missing_n += len(missing)
        shown += 1
        extra = f"; {len(missing)} without a size" if missing else ""
        print(f"  {tier}: {total:.1f} GiB{extra}")
    if shown > 1:
        extra = f" plus {missing_n} repo(s) with no size" if missing_n else ""
        print(f"  measured total: {grand:.1f} GiB ({grand / 1024:.2f} TiB){extra}")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _load_index(dest: Path) -> dict:
    """index.json, or, when it is missing or can't be used, one rebuilt from the ARCHIVE.json files (a bad
    file is kept as index.json.corrupt or index.json.corrupt.<n> without overwriting earlier
    backups), so earlier archives never drop out of the index."""
    path = dest / "index.json"
    if not path.is_file():
        return _rebuilt_index(dest)
    loaded = _read_json(path)
    if isinstance(loaded, dict) and isinstance(loaded.get("models"), list):
        return loaded
    n = 0
    while True:
        backup = path.with_name("index.json.corrupt" if n == 0 else f"index.json.corrupt.{n}")
        try:
            os.link(path, backup)
            break
        except FileExistsError:
            n += 1
        except OSError:  # no hard links here (exFAT, some FUSE and network mounts): copy, never overwriting
            try:
                with open(path, "rb") as src, open(backup, "xb") as dst:
                    shutil.copyfileobj(src, dst)
                break
            except FileExistsError:
                n += 1
    path.unlink()
    print(f"  {path} was unusable: kept as {backup.name}, rebuilt from the ARCHIVE.json files", file=sys.stderr)
    return _rebuilt_index(dest)


def _rebuilt_index(dest: Path) -> dict:
    """One row per repo, the newest: a repo whose catalog category changed has a folder, and a sidecar, under each."""
    rows = [_read_json(sidecar) for sidecar in sorted(dest.glob("*/*/*/ARCHIVE.json"))]
    newest: dict[str, dict] = {}
    for row in sorted((r for r in rows if isinstance(r, dict)), key=lambda r: str(r.get("archived_at") or "")):
        newest[str(row.get("repo"))] = row
    return {"models": list(newest.values())}


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # ValueError covers bad UTF-8 and bad JSON
        return None


def _record(dest: Path, model: dict, tool: str, revision: str | None) -> None:
    entry = {
        "repo": model["repo"],
        "category": model["category"],
        "tier": model["tier"],
        "license": model["license"],
        "why": model["why"],
        "archived_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool": tool,
        "revision": revision,
    }
    folder = model_dir(dest, model)
    _write_json(folder / "ARCHIVE.json", entry)
    index_path = dest / "index.json"
    dest.mkdir(parents=True, exist_ok=True)
    lock_path = dest / ".index.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            index = _load_index(dest)
            others = [row for row in index["models"] if isinstance(row, dict) and row.get("repo") != model["repo"]]
            others.append(entry)
            index["models"] = others
            index["updated_at"] = entry["archived_at"]
            _write_json(index_path, index)
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def _revision(repo: str) -> str | None:
    if downloader() != "huggingface_hub":
        return None
    from huggingface_hub import HfApi

    try:
        return HfApi().model_info(repo).sha
    except Exception as exc:  # the snapshot can still be worth keeping
        print(f"  revision lookup failed ({exc}); continuing", file=sys.stderr)
        return None


# Ends a download that hangs, by the CLI or the library. The largest catalog repo is about 1.5 TB, which takes some 35 hours
# at 100 Mbit/s, and a re-run resumes, so this is generous rather than tight.
DOWNLOAD_TIMEOUT_S = 3 * 24 * 3600

# `python -c` looks for modules in the current directory first. That may be a downloaded model's folder, so drop it.
_SNAPSHOT = (
    "import sys; sys.path[:] = [p for p in sys.path if p]; from huggingface_hub import snapshot_download; "
    "snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], revision=sys.argv[3] or None)"
)


def _download(repo: str, folder: Path, revision: str | None = None) -> str:
    tool = downloader()
    if not tool:
        raise RuntimeError(
            "install the Hugging Face CLI (uv tool install huggingface_hub) "
            "or pip install huggingface_hub"
        )
    folder.mkdir(parents=True, exist_ok=True)
    if tool == "huggingface_hub":
        # snapshot_download has no overall deadline, so it runs in a child process the timeout can end.
        cmd = [sys.executable, "-c", _SNAPSHOT, repo, str(folder), revision or ""]
    else:
        cmd = [tool, "download", repo, "--local-dir", str(folder)]
        if revision:
            cmd.extend(["--revision", revision])
    subprocess.run(cmd, check=True, timeout=DOWNLOAD_TIMEOUT_S)
    return tool


def archive_models(models: list[dict], dest: Path, *, dry_run: bool) -> int:
    tool = downloader()
    if not dry_run and not tool:
        print(
            "No downloader found. Install the Hugging Face CLI "
            "(uv tool install huggingface_hub) or pip install huggingface_hub.",
            file=sys.stderr,
        )
        return 1
    failures = 0
    for model in models:
        folder = model_dir(dest, model)
        if dry_run:
            via = tool or "huggingface_hub or hf"
            print(f"would download {model['repo']} -> {folder} via {via}")
            continue
        print(f"downloading {model['repo']} -> {folder}")
        try:
            revision = _revision(model["repo"])
            used = _download(model["repo"], folder, revision)
            _record(dest, model, used, revision)
        except Exception as exc:
            failures += 1
            print(f"  failed {model['repo']}: {exc}", file=sys.stderr)
            print(
                "  if this repo is gated, accept its license on huggingface.co "
                "and export HF_TOKEN",
                file=sys.stderr,
            )
    if not dry_run:
        print(f"\n{len(models) - failures} archived, {failures} failed, under {dest}")
    return 1 if failures else 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="fetch weights (default is list only)")
    parser.add_argument("--dry-run", action="store_true", help="with --download, print the plan and write nothing")
    parser.add_argument("--tier", action="append", help="practical, server, flagship (repeatable or comma-separated)")
    parser.add_argument("--category", action="append", help="text, voice, image, video, embed")
    parser.add_argument("--repo", action="append", help="only this org/name (repeatable)")
    parser.add_argument(
        "--vram",
        help="keep models whose vram_gb fits in this many GB (or 'auto' via nvidia-smi)",
    )
    parser.add_argument("--dest", type=Path, help="archive root (default $MODEL_ARCHIVE_DIR or ~/model-archive)")
    parser.add_argument(
        "--allow-large",
        action="store_true",
        help="required to download server or flagship tiers",
    )
    parser.add_argument(
        "--allow-inside-repo",
        action="store_true",
        help="allow --dest inside this git checkout",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    loaded = load_repo_dotenv()
    if "HF_TOKEN" in loaded or "HUGGING_FACE_HUB_TOKEN" in loaded:
        print("Using HF_TOKEN from .env.")
    args = _parser().parse_args(argv)
    try:
        tiers = _split_csv(args.tier, TIERS, "--tier")
        categories = _split_csv(args.category, CATEGORIES, "--category")
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 2
    repos = set(args.repo) if args.repo else None
    max_vram: float | None = None
    if args.vram is not None:
        if args.vram == "auto":
            max_vram = detect_vram_gb()
            if max_vram is None:
                print("nvidia-smi did not report VRAM; pass --vram with a number of GB", file=sys.stderr)
                return 2
            print(f"Largest GPU reports {max_vram:.1f} GB.")
        else:
            try:
                max_vram = float(args.vram)
            except ValueError:
                print("--vram must be a number of GB above 0, or auto", file=sys.stderr)
                return 2
            if not math.isfinite(max_vram) or max_vram <= 0:
                print("--vram must be a number of GB above 0, or auto", file=sys.stderr)
                return 2
    try:
        models = select_models(
            load_catalog(), tiers=tiers, categories=categories, repos=repos
        )
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    if repos is not None:
        known = {model["repo"] for model in load_catalog()}
        unknown = repos - known
        if unknown:
            print(f"not in the catalog: {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2

    unknown_vram: list[dict] = []
    if max_vram is not None:
        models, unknown_vram, _over_budget = partition_vram(models, max_vram)

    if not args.download:
        print(f"Open-weight archive catalog ({CATALOG_PATH.name}), list only.")
        print("Pass --download to fetch. With no --tier, that fetches practical only.")
        print("Server and flagship need --allow-large (flagship text starts around 1 TiB).")
        if max_vram is not None:
            print(f"Filtered to weights that fit in {max_vram:g} GB of GPU memory.")
        _print_catalog(models)
        _print_disk(models)
        if unknown_vram:
            names = ", ".join(model["repo"] for model in unknown_vram)
            print(f"\nNo vram_gb, left out of this filter: {names}")
        print("\n  python3 scripts/archive_models.py --download --tier practical")
        print("  python3 scripts/archive_models.py --vram 24")
        print("  python3 scripts/archive_models.py --download --tier server --allow-large")
        print("  python3 scripts/archive_models.py --download --tier flagship --allow-large")
        return 0

    # A named --repo is that repo, whatever its tier. Otherwise an omitted
    # --tier means the workstation set, not the terabyte flagships.
    if tiers is None and repos is None:
        tiers = {"practical"}
    models = select_models(load_catalog(), tiers=tiers, categories=categories, repos=repos)
    if max_vram is not None:
        models, unknown_vram, _over_budget = partition_vram(models, max_vram)
        if unknown_vram:
            names = ", ".join(model["repo"] for model in unknown_vram)
            print(f"No vram_gb, left out: {names}", file=sys.stderr)
    if not models:
        print("nothing selected", file=sys.stderr)
        return 2
    large = [model["repo"] for model in models if model["tier"] in LARGE_TIERS]
    if large and not args.allow_large and not args.dry_run:
        print(
            "server and flagship downloads need --allow-large "
            "(Kimi K3.1 Pro alone is 1.42 TiB): " + ", ".join(large),
            file=sys.stderr,
        )
        return 2

    dest = (args.dest or default_dest()).expanduser()
    root = git_root(Path(__file__).resolve())
    if root is not None and dest_inside_repo(dest, root) and not args.allow_inside_repo:
        print(f"refusing to archive inside {root}. Pass --allow-inside-repo or another --dest.", file=sys.stderr)
        return 2
    return archive_models(models, dest, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
