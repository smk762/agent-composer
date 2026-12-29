"""Every setting in .env.example reaches a container, and every setting a service reads is documented (#267). Stdlib only.

No service has an ``env_file``, so a ``.env`` line does nothing unless docker-compose.yml hands it to the service that
reads it.
"""

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SERVICES = {
    "rag-chat": "rag-chat/app",
    "rag-ingest": "rag-ingest/app",
    "modernbert": "modernbert/app",
    "infinity": "infinity-manager",
}
NAME = r"[A-Z][A-Z0-9_]+"
READ = re.compile(
    rf"(?:getenv|environ\.get|settings\.get|get_int|env_flag|bearer|_model_list|_mb_table)\(\s*[\"']({NAME})[\"']"
    rf"|environ\[[\"']({NAME})[\"']\]"
)


def _reads(folder: str) -> set[str]:
    """The variables the service's own code reads (not argus-cortex's)."""
    files = [p for p in (REPO / folder).rglob("*.py") if "tests" not in p.relative_to(REPO).parts]
    return {a or b for p in files for a, b in READ.findall(p.read_text(encoding="utf-8"))}


def _blocks(code: str) -> dict[str, str]:
    """Each service's lines in docker-compose.yml (comment lines already removed)."""
    services = code[code.index("services:\n"):code.index("\nnetworks:\n")]
    return {m[1]: m[2] for m in re.finditer(r"(?m)^  ([a-z][a-z-]*):\n((?:    .*\n|\s*\n)+)", services + "\n")}


def _taken_from_env(text: str) -> set[str]:
    """The ``.env`` names this compose text reads: ``${NAME…}``, or a bare ``- NAME`` pass-through."""
    return set(re.findall(rf"\$\{{({NAME})", text)) | set(re.findall(rf"(?m)^\s*- ({NAME})$", text))


class EnvSettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        compose = (REPO / "docker-compose.yml").read_text(encoding="utf-8")
        self.compose = re.sub(r"(?m)^\s*#.*\n", "", compose)
        example = (REPO / ".env.example").read_text(encoding="utf-8")
        self.example = set(re.findall(rf"(?m)^(?:# ?)?({NAME})=", example))
        self.blocks = _blocks(self.compose)

    def test_the_parsers_see_the_services(self) -> None:
        self.assertLessEqual(set(SERVICES), set(self.blocks))
        for service, folder in SERVICES.items():
            self.assertGreater(len(_reads(folder)), 5, service)
        self.assertGreater(len(self.example), 50)

    def test_every_env_example_setting_is_used_by_compose(self) -> None:
        self.assertEqual(sorted(self.example - _taken_from_env(self.compose)), [])

    def test_every_env_example_setting_reaches_the_services_that_read_it(self) -> None:
        for service, folder in SERVICES.items():
            with self.subTest(service=service):
                missing = (self.example & _reads(folder)) - _taken_from_env(self.blocks[service])
                self.assertEqual(sorted(missing), [], f"add these to {service}'s environment in docker-compose.yml")

    def test_every_setting_a_service_reads_is_documented(self) -> None:
        doc = set(re.findall(NAME, (REPO / "docs" / "configuration.md").read_text(encoding="utf-8")))
        for service, folder in SERVICES.items():
            with self.subTest(service=service):
                self.assertEqual(sorted(_reads(folder) - doc), [], "add these to docs/configuration.md")


if __name__ == "__main__":
    unittest.main()
