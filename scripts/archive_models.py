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

Weights go to $MODEL_ARCHIVE_DIR or ~/model-archive, never into this repo,
unless you pass --allow-inside-repo. Needs huggingface_hub, or the hf /
huggingface-cli commands. HF_TOKEN is read from the environment for gated
repos and is never printed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parent / "model_archive_catalog.json"
TIERS = ("practical", "server", "flagship")
CATEGORIES = ("text", "voice", "image", "video", "embed")
LARGE_TIERS = frozenset({"server", "flagship"})
_REQUIRED = ("repo", "category", "tier", "license", "why")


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


def repo_parts(repo: str) -> tuple[str, str]:
    parts = repo.split("/")
    if len(parts) != 2 or not all(parts) or any(part in {".", ".."} for part in parts):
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


def model_dir(dest: Path, model: dict) -> Path:
    org, name = repo_parts(model["repo"])
    return dest / model["category"] / org / name


def git_root(start: Path) -> Path | None:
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
    return chosen or None


def _print_catalog(models: list[dict]) -> None:
    current = ""
    for model in models:
        if model["category"] != current:
            current = model["category"]
            print(f"\n{current}")
        size = model.get("size_gib")
        size_note = f"  {size:g} GiB" if isinstance(size, (int, float)) else ""
        print(f"  [{model['tier']}] {model['repo']}{size_note}")
        print(f"         {model['why']}")
        print(f"         license: {model['license']}")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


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
    index: dict = {"models": []}
    if index_path.is_file():
        try:
            loaded = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(loaded.get("models"), list):
                index = loaded
        except json.JSONDecodeError:
            index = {"models": []}
    others = [row for row in index["models"] if row.get("repo") != model["repo"]]
    others.append(entry)
    index["models"] = others
    index["updated_at"] = entry["archived_at"]
    _write_json(index_path, index)


def _revision(repo: str) -> str | None:
    if downloader() != "huggingface_hub":
        return None
    from huggingface_hub import HfApi

    try:
        return HfApi().model_info(repo).sha
    except Exception as exc:  # the snapshot can still be worth keeping
        print(f"  revision lookup failed ({exc}); continuing", file=sys.stderr)
        return None


def _download(repo: str, folder: Path) -> str:
    tool = downloader()
    if not tool:
        raise RuntimeError(
            "install huggingface_hub (pip install huggingface_hub) or put hf on PATH"
        )
    folder.mkdir(parents=True, exist_ok=True)
    if tool == "huggingface_hub":
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=repo, local_dir=str(folder))
        return tool
    cmd = [tool, "download", repo, "--local-dir", str(folder)]
    subprocess.run(cmd, check=True)
    return tool


def archive_models(models: list[dict], dest: Path, *, dry_run: bool) -> int:
    tool = downloader()
    if not dry_run and not tool:
        print(
            "No downloader found. pip install huggingface_hub, or install the hf CLI.",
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
            used = _download(model["repo"], folder)
            _record(dest, model, used, _revision(model["repo"]))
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
    args = _parser().parse_args(argv)
    try:
        tiers = _split_csv(args.tier, TIERS, "--tier")
        categories = _split_csv(args.category, CATEGORIES, "--category")
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return 2
    repos = set(args.repo) if args.repo else None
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

    if not args.download:
        print(f"Open-weight archive catalog ({CATALOG_PATH.name}), list only.")
        print("Pass --download to fetch. With no --tier, that fetches practical only.")
        print("Server and flagship need --allow-large (flagship text starts around 1 TiB).")
        _print_catalog(models if (tiers or categories or repos) else load_catalog())
        print("\n  python3 scripts/archive_models.py --download --tier practical")
        print("  python3 scripts/archive_models.py --download --tier server --allow-large")
        print("  python3 scripts/archive_models.py --download --tier flagship --allow-large")
        return 0

    # A named --repo is that repo, whatever its tier. Otherwise an omitted
    # --tier means the workstation set, not the terabyte flagships.
    if tiers is None and repos is None:
        tiers = {"practical"}
    models = select_models(load_catalog(), tiers=tiers, categories=categories, repos=repos)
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
