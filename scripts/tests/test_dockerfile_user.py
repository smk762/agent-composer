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
    """(INSTRUCTION, args) per line, with continuation lines joined and comments dropped."""
    text = re.sub(r"\\\n", " ", dockerfile.read_text())
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            word, _, rest = line.partition(" ")
            out.append((word.upper(), rest.strip()))
    return out


def _service_block(name: str) -> str:
    match = re.search(rf"^  {re.escape(name)}:\n((?:    .*\n|\s*\n)*)", COMPOSE, re.M)
    if match is None:
        raise AssertionError(f"service {name} not found in docker-compose.yml")
    return match.group(1)


def _named_volumes(block: str) -> set[str]:
    """Named volumes (not bind mounts) a service block mounts."""
    return set(re.findall(r"^\s*-\s*([A-Za-z0-9_]+):/", block, re.M))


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

    def test_image_user_has_the_uid_volume_perms_chowns_to(self) -> None:
        for context in SERVICES.values():
            with self.subTest(dockerfile=f"{context}/Dockerfile"):
                text = (ROOT / context / "Dockerfile").read_text()
                self.assertRegex(text, rf"useradd --uid {UID} ")

    def test_volume_perms_covers_every_service_volume(self) -> None:
        perms = _service_block("volume-perms")
        self.assertIn(f"chown -h {UID}:{UID}", perms)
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
