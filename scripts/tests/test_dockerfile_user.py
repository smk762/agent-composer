"""The service images run as an unprivileged user, and compose hands them their volumes.
Stdlib only:

    python3 -m unittest discover -s scripts/tests

Each Dockerfile's last ``USER`` must name someone other than root and come before its
``CMD``/``ENTRYPOINT``. Volumes made by the older root images keep root-owned files, so
compose's ``volume-perms`` one-shot must chown every named volume those services mount,
and each service must wait for it.
"""

import re
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = (ROOT / "docker-compose.yml").read_text()
# Compose service name -> build context. Ollama, MinIO and cloudflared are upstream images.
SERVICES = {
    "infinity": "infinity-manager",
    "modernbert": "modernbert",
    "rag-chat": "rag-chat",
    "rag-ingest": "rag-ingest",
}
UID = "10001"


_FROM_ARG = re.compile(r"^\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?$")


def _from_image_ref(args: str) -> str:
    """The image token of a FROM argument list, skipping flags such as --platform."""
    tokens = args.split()
    while tokens and tokens[0].startswith("--"):
        tokens.pop(0)
    if len(tokens) >= 2 and tokens[-2].upper() == "AS":
        tokens = tokens[:-2]
    return tokens[0] if tokens else ""


def _arg_defaults(text: str) -> dict[str, str]:
    defaults: dict[str, str] = {}
    for match in re.finditer(r"^ARG\s+([A-Za-z_][A-Za-z0-9_]*)=(\S+)", text, re.M | re.I):
        defaults[match.group(1)] = match.group(2).strip("\"'")
    return defaults


def _resolve_from_image(image: str, defaults: dict[str, str]) -> str:
    """ARG-substituted names are pinned only when the ARG default itself is pinned."""
    match = _FROM_ARG.fullmatch(image)
    if not match:
        return image
    return defaults.get(match.group(1), image)


def _instructions(dockerfile: Path) -> list[tuple[str, str]]:
    """(INSTRUCTION, args) of the final build stage (after the last FROM: each FROM resets the
    user to root), with comments dropped and continuation lines joined. Comments go first, as
    Docker drops them: a comment's trailing backslash continues nothing."""
    lines = [line for line in dockerfile.read_text().splitlines() if not line.lstrip().startswith("#")]
    # Docker skips blank lines that follow a continuation backslash.
    text = re.sub(r"\\\n(?:[ \t]*\n)*", " ", "\n".join(lines))
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            word, *rest = line.split(None, 1)  # Docker takes any whitespace after the keyword
            out.append((word.upper(), rest[0] if rest else ""))
    froms = [i for i, (word, _) in enumerate(out) if word == "FROM"]
    return out[froms[-1] + 1:] if froms else out


def _service_block(name: str, compose: str = COMPOSE) -> str:
    """The service's body, looked up under ``services:`` only: ``volumes:``/``networks:`` also have
    two-space children, and one named like a service must not stand in for it (0afa67b19f). A last
    line without a trailing newline is kept."""
    section = re.search(r"^services:[ \t]*\n(.*?)(?=^\S|\Z)", compose, re.M | re.S)
    match = section and re.search(rf"^  {re.escape(name)}:[ \t]*\n((?:    .*(?:\n|\Z)|[ \t]*\n)*)",
                                  section.group(1), re.M)
    if not match:
        raise AssertionError(f"service {name} not found in docker-compose.yml")
    return match.group(1)


def _strip_comment(value: str) -> str:
    """Drop an unquoted YAML inline comment (whitespace + ``#...``) from *value*."""
    in_quote: str | None = None
    for idx, ch in enumerate(value):
        if in_quote:
            if ch == in_quote:
                in_quote = None
        elif ch in ("'", '"'):
            in_quote = ch
        elif ch == "#" and (idx == 0 or value[idx - 1].isspace()):
            return value[:idx].rstrip()
    return value.rstrip()


def _volume_entries(block: str) -> list[str | dict[str, str]]:
    """The items of the service's ``volumes:`` list: a short-syntax string, or a long-syntax
    entry as ``{key: value}`` (nested keys flattened in). Other lists (``secrets:``,
    ``configs:``, ``ports:``) are not read: their ``source:`` keys aren't volumes. A flow list of
    short-syntax strings on the ``volumes:`` line is read; any other value there (an alias, a
    flow mapping) fails the test rather than read as no volumes."""
    lines = block.splitlines()
    for i, line in enumerate(lines):
        head = re.match(r"^(\s*)volumes:(?:\s*$|\s+#|\s*(\S.*?)\s*$)", line)
        if head:
            break
    else:
        return []
    if head.group(2):
        # Flow style, ``volumes: ["./data:/data", vol:/x]`` (bfaa86662b): read it, or fail loudly on
        # anything else, never return [] for a list that mounts something.
        inline = _strip_comment(head.group(2))
        flow = re.fullmatch(r"\[(.*)\]", inline)
        if flow is None or "{" in flow.group(1):
            raise AssertionError(f"unsupported volumes syntax: {line.strip()!r}")
        return [item.strip().strip("\"'") for item in flow.group(1).split(",") if item.strip()]
    indent, items = len(head.group(1)), []
    item_depth: int | None = None
    for line in lines[i + 1:]:
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        depth = len(line) - len(line.lstrip())
        if depth < indent or (depth == indent and not text.startswith("-")):
            break  # the next key of the service
        if text.startswith("-"):
            if item_depth is None:
                item_depth = depth
            if depth != item_depth:
                continue  # nested sequence inside the current long-syntax entry
            text = text[1:].strip()
            if text.startswith(("{", "[")):
                raise AssertionError(f"unsupported volumes syntax: {line.strip()!r}")
            if re.match(r"^[A-Za-z_][\w-]*:(\s|$)", text):
                items.append({})
            else:
                items.append(_strip_comment(text).strip("\"'"))
        elif not items:
            raise AssertionError(f"unsupported volumes syntax: {line.strip()!r}")
        if isinstance(items[-1], dict) and (kv := re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", text)):
            items[-1][kv.group(1)] = _strip_comment(kv.group(2).strip()).strip("\"'")
    return items


def _named_volumes(block: str) -> set[str]:
    """Named volumes (not bind mounts: those start with ., / or ~) a service block mounts,
    in short syntax (quoted or not) or long syntax (``source:`` under ``type: volume``)."""
    out = set()
    for item in _volume_entries(block):
        if isinstance(item, str):
            m = re.match(r"^([A-Za-z0-9_][A-Za-z0-9_.-]*):/", item)
            if m:
                out.add(m.group(1))
        elif item.get("type") == "volume" and item.get("source"):
            out.add(item["source"])
    return out


class DockerfileUserTests(unittest.TestCase):
    def test_last_user_is_not_root_and_precedes_the_command(self) -> None:
        for context in SERVICES.values():
            with self.subTest(dockerfile=f"{context}/Dockerfile"):
                instructions = _instructions(ROOT / context / "Dockerfile")
                users = [i for i, (word, _) in enumerate(instructions) if word == "USER"]
                self.assertTrue(users, "no USER: the container runs as root")
                user = instructions[users[-1]][1].split(":")[0]
                self.assertNotIn(user, {"root", "0"})
                runs = [i for i, (word, _) in enumerate(instructions) if word in {"CMD", "ENTRYPOINT"}]
                self.assertTrue(runs, "no CMD or ENTRYPOINT")
                self.assertLess(users[-1], min(runs), "USER must come before CMD/ENTRYPOINT")

    def test_infinity_image_owns_its_data_dir(self) -> None:
        # /data itself, not just /data/hf: a fresh volume at /data inherits the owner.
        text = (ROOT / "infinity-manager" / "Dockerfile").read_text()
        self.assertRegex(text, r"chown app:app /data[ \n]")

    def test_base_images_are_pinned(self) -> None:
        for context in SERVICES.values():
            with self.subTest(dockerfile=f"{context}/Dockerfile"):
                text = (ROOT / context / "Dockerfile").read_text()
                defaults = _arg_defaults(text)
                for raw in re.findall(r"^FROM\s+(.+)$", text, re.M | re.I):
                    image = _resolve_from_image(_from_image_ref(raw), defaults)
                    name, _, digest = image.partition("@")
                    tag = name.rsplit("/", 1)[-1].partition(":")[2]
                    with self.subTest(image=image):
                        # A digest is the strongest pin; without one, a tag other than latest.
                        # A bare ARG with no default stays unpinned.
                        self.assertTrue(digest.startswith("sha256:") or (tag and tag != "latest"),
                                        "pin a version tag (or digest)")

    def test_pin_check_accepts_a_digest_and_refuses_latest(self) -> None:
        import tempfile
        digest = "sha256:" + "a" * 64
        cases = {f"python@{digest}": 0, f"ghcr.io/x/py:3.11@{digest}": 0, "python:3.11-slim": 0,
                 "python:latest": 1, "python": 1}
        for image, failures in cases.items():
            with self.subTest(image=image), tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "ctx").mkdir()
                (Path(tmp) / "ctx" / "Dockerfile").write_text(f"FROM {image}\nUSER app\nCMD x\n")
                result = unittest.TestResult()
                with mock.patch.dict(self.test_base_images_are_pinned.__func__.__globals__,
                                     ROOT=Path(tmp), SERVICES={"svc": "ctx"}):
                    DockerfileUserTests("test_base_images_are_pinned").run(result)
                self.assertEqual(len(result.failures), failures, result.failures)

    def test_pin_check_skips_from_flags_and_reads_arg_defaults(self) -> None:
        # pack-agent-composer-e7847938ce: FROM --platform=... used to capture the flag as the image.
        import tempfile
        cases = {
            "FROM --platform=$BUILDPLATFORM python:3.11-slim\nUSER app\nCMD x\n": 0,
            "FROM --platform=linux/amd64 python:latest\nUSER app\nCMD x\n": 1,
            "ARG BASE=python:3.12-slim\nFROM ${BASE}\nUSER app\nCMD x\n": 0,
            "ARG BASE\nFROM ${BASE}\nUSER app\nCMD x\n": 1,
        }
        for dockerfile, failures in cases.items():
            with self.subTest(dockerfile=dockerfile), tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "ctx").mkdir()
                (Path(tmp) / "ctx" / "Dockerfile").write_text(dockerfile)
                result = unittest.TestResult()
                with mock.patch.dict(self.test_base_images_are_pinned.__func__.__globals__,
                                     ROOT=Path(tmp), SERVICES={"svc": "ctx"}):
                    DockerfileUserTests("test_base_images_are_pinned").run(result)
                self.assertEqual(len(result.failures), failures, result.failures)

    def test_parser_drops_comments_before_joining_and_reads_the_final_stage(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Dockerfile"
            path.write_text("FROM a AS build\nUSER app\nFROM b\n# note \\\nUSER root\nCMD x\n")
            self.assertEqual(_instructions(path), [("USER", "root"), ("CMD", "x")])

    def test_blank_lines_inside_a_continuation_are_joined(self) -> None:
        # pack-agent-composer-b6a784aa19: Docker skips empty lines after a trailing backslash.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Dockerfile"
            path.write_text("FROM b\nRUN echo hi \\\n\nUSER app\nCMD x\n")
            instructions = _instructions(path)
            self.assertEqual([word for word, _ in instructions], ["RUN", "CMD"])
            self.assertIn("USER app", instructions[0][1])

    def test_a_tab_separates_an_instruction_from_its_arguments(self) -> None:
        # pack-agent-composer-47b354e49e: "USER<tab>root" read as one word, so it was never checked.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Dockerfile"
            path.write_text("FROM\tb\nUSER\troot\nCMD x\n")
            self.assertEqual(_instructions(path), [("USER", "root"), ("CMD", "x")])

    def test_service_lookup_reads_only_the_services_section(self) -> None:
        # pack-agent-composer-0afa67b19f: a top-level volume named like a service shadowed it.
        compose = ("volumes:\n  rag-chat:\n    driver: local\n"
                   "services:\n  rag-chat:\n    image: x\n    user: \"10001\"")
        block = _service_block("rag-chat", compose)
        self.assertIn("image: x", block)
        self.assertIn('user: "10001"', block)  # the last line, with no newline after it
        with self.assertRaises(AssertionError):
            _service_block("rag-chat", "volumes:\n  rag-chat:\n    driver: local\n")

    def test_flow_style_volumes_are_read_not_skipped(self) -> None:
        # pack-agent-composer-bfaa86662b: "volumes: [...]" used to read as no volumes at all.
        self.assertEqual(_volume_entries('    image: x\n    volumes: ["./data:/data", cache:/c]\n'),
                         ["./data:/data", "cache:/c"])
        self.assertEqual(_volume_entries("    volumes: []\n"), [])
        # pack-agent-composer-58ecf98589: trailing comments on flow-style volumes are valid YAML.
        self.assertEqual(_volume_entries('    volumes: ["./data:/data"]  # app data\n'), ["./data:/data"])
        self.assertEqual(_volume_entries("    volumes: [vol:/v]  # mounts\n"), ["vol:/v"])
        with self.assertRaises(AssertionError):
            _volume_entries("    volumes: [{type: volume, source: v}]\n")

    def test_named_volume_forms(self) -> None:
        block = ('    volumes:\n      - rag-data:/data\n      - "q.store:/q"\n      - ./x:/x\n'
                 '      - type: volume\n        source: long_vol\n        target: /l\n')
        self.assertEqual(_named_volumes(block), {"rag-data", "q.store", "long_vol"})

    def test_nested_sequence_inside_a_long_syntax_entry_is_not_a_volume(self) -> None:
        # pack-agent-composer-894a4256c1: a nested `- rw` used to become its own volume item.
        block = (
            "    volumes:\n"
            "      - type: bind\n"
            "        source: ./data\n"
            "        target: /data\n"
            "        bind:\n"
            "          options:\n"
            "            - rw\n"
        )
        items = _volume_entries(block)
        self.assertEqual(len(items), 1)
        self.assertIsInstance(items[0], dict)
        self.assertEqual(items[0]["type"], "bind")
        self.assertEqual(items[0]["source"], "./data")
        self.assertEqual(items[0]["target"], "/data")
        self.assertNotIn("rw", items)

    def test_flow_mapping_volume_item_fails_rather_than_read_as_a_path(self) -> None:
        # pack-agent-composer-3e9d3640ae: `- {type: bind, ...}` used to be stored as a string.
        with self.assertRaises(AssertionError):
            _volume_entries("    volumes:\n      - {type: volume, source: v, target: /v}\n")

    def test_trailing_inline_comments_are_stripped_from_volume_entries(self) -> None:
        # pack-agent-composer-6a62a0eeda: inline comments must not pollute short- or long-syntax entries.
        block = (
            '    volumes:\n'
            '      - ./data:/data  # app data\n'
            '      - "q.store:/q" # note\n'
            '      - type: volume  # named\n'
            '        source: long_vol  # data vol\n'
            '        target: /l  # mountpoint\n'
        )
        self.assertEqual(
            _volume_entries(block),
            [
                "./data:/data",
                "q.store:/q",
                {"type": "volume", "source": "long_vol", "target": "/l"},
            ],
        )
        self.assertEqual(_named_volumes(block), {"q.store", "long_vol"})

    def test_unreadable_inline_volumes_fail_rather_than_read_as_none(self) -> None:
        # Values this can't read (a plain flow list it can) would otherwise check nothing.
        for inline in ("*common_volumes", "[vol:/v,"):
            with self.subTest(inline=inline), self.assertRaises(AssertionError):
                _volume_entries(f"    volumes: {inline}\n    ports: []\n")
        # A comment after the key is not a value.
        self.assertEqual(_named_volumes("    volumes:  # mounts\n      - rag-data:/data\n"), {"rag-data"})

    def test_non_dash_line_before_first_volume_item_raises_assertion_error(self) -> None:
        # pack-agent-composer-5261f6612e: mapping/anchor under volumes: must fail cleanly, not IndexError.
        for block in (
            "    volumes:\n      <<: *common_volumes\n",
            "    volumes:\n      source: myvol\n",
        ):
            with self.subTest(block=block), self.assertRaises(AssertionError):
                _volume_entries(block)

    def test_only_volume_type_entries_of_the_volumes_list_count(self) -> None:
        # A secret's or config's source, or a bind written without ./ or /, isn't a named volume.
        block = ('    volumes:\n      - type: bind\n        source: relative_dir\n        target: /b\n'
                 '      - type: volume\n        source: real_vol\n        target: /r\n'
                 '    secrets:\n      - source: hmac_key\n        target: hmac\n'
                 '    configs:\n      - source: app_conf\n')
        self.assertEqual(_named_volumes(block), {"real_vol"})

    def test_image_user_has_the_uid_volume_perms_chowns_to(self) -> None:
        for context in SERVICES.values():
            with self.subTest(dockerfile=f"{context}/Dockerfile"):
                text = (ROOT / context / "Dockerfile").read_text()
                self.assertRegex(text, rf"useradd --uid {UID} ")

    def test_volume_perms_covers_every_service_volume(self) -> None:
        perms = _service_block("volume-perms")
        # find walks every file under /v, so the per-file chown is recursive.
        self.assertIn("find /v -mindepth 1", perms)
        self.assertIn(f"-exec chown -h {UID}:{UID}", perms)
        covered = _named_volumes(perms)
        for service in SERVICES:
            block = _service_block(service)
            with self.subTest(service=service):
                self.assertLessEqual(_named_volumes(block), covered)
                self.assertRegex(
                    block,
                    r"volume-perms:\n\s+condition: service_completed_successfully",
                    "the service must wait for volume-perms",
                )


if __name__ == "__main__":
    unittest.main()
