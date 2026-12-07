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


def _instructions(dockerfile: Path) -> list[tuple[str, str]]:
    """(INSTRUCTION, args) of the final build stage (after the last FROM: each FROM resets the
    user to root), with comments dropped and continuation lines joined. Comments go first, as
    Docker drops them: a comment's trailing backslash continues nothing."""
    lines = [line for line in dockerfile.read_text().splitlines() if not line.lstrip().startswith("#")]
    text = re.sub(r"\\\n", " ", "\n".join(lines))
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            word, _, rest = line.partition(" ")
            out.append((word.upper(), rest.strip()))
    froms = [i for i, (word, _) in enumerate(out) if word == "FROM"]
    return out[froms[-1] + 1:] if froms else out


def _service_block(name: str) -> str:
    match = re.search(rf"^  {re.escape(name)}:\n((?:    .*\n|\s*\n)*)", COMPOSE, re.M)
    if match is None:
        raise AssertionError(f"service {name} not found in docker-compose.yml")
    return match.group(1)


def _named_volumes(block: str) -> set[str]:
    """Named volumes (not bind mounts: those start with ., / or ~) a service block mounts,
    in short syntax (quoted or not) or long syntax (``source:`` under ``type: volume``)."""
    short = re.findall(r"""^\s*-\s*["']?([A-Za-z0-9_][A-Za-z0-9_.-]*):/""", block, re.M)
    long_ = re.findall(r"^\s*source:\s*[\"']?([A-Za-z0-9_][A-Za-z0-9_.-]*)[\"']?\s*$", block, re.M)
    return set(short) | set(long_)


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
                for image in re.findall(r"^FROM\s+(\S+)", text, re.M | re.I):
                    last = image.split("@")[0].rsplit("/", 1)[-1]
                    tag = last.partition(":")[2]
                    with self.subTest(image=image):
                        self.assertTrue(tag and tag != "latest", "pin a version tag (or digest)")

    def test_parser_drops_comments_before_joining_and_reads_the_final_stage(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Dockerfile"
            path.write_text("FROM a AS build\nUSER app\nFROM b\n# note \\\nUSER root\nCMD x\n")
            self.assertEqual(_instructions(path), [("USER", "root"), ("CMD", "x")])

    def test_named_volume_forms(self) -> None:
        block = ('    volumes:\n      - rag-data:/data\n      - "q.store:/q"\n      - ./x:/x\n'
                 '      - type: volume\n        source: long_vol\n        target: /l\n')
        self.assertEqual(_named_volumes(block), {"rag-data", "q.store", "long_vol"})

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
