"""CVE-2025-66471 & CVE-2026-21441: urllib3 before 2.6.3 allows decompression resource exhaustion
in streaming responses (and redirect responses).

boto3/botocore pulls urllib3 in transitively; requirements.txt must pin a patched urllib3
(>=2.6.3,<3) compatible with botocore 1.37.13 on Python 3.12.
"""

import re
import unittest
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"

_PINNED = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?P<op>==|>=|~=|!=|<=|<|>|\[)")


def _req_spec(name: str) -> str:
    for raw in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        match = _PINNED.match(line)
        if match and match.group("name").lower() == name.lower():
            return line
    raise AssertionError(f"{name} is not pinned in {REQUIREMENTS.name}")


def _version_tuple(spec: str) -> tuple[int, ...]:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", spec)
    if not match:
        raise AssertionError(f"no version in {spec!r}")
    return tuple(int(part) for part in match.groups())


class Urllib3CveTests(unittest.TestCase):
    def test_requirements_pin_patched_urllib3(self) -> None:
        spec = _req_spec("urllib3")
        self.assertRegex(spec, r"^urllib3(==|>=|~=)")
        ver = _version_tuple(spec)
        self.assertGreaterEqual(ver, (2, 6, 3))
        self.assertLess(ver, (3, 0, 0))
        if "==" not in spec.split("[", 1)[0]:
            ceiling = re.search(r"<\s*(\d+\.\d+\.\d+)", spec)
            if ceiling:
                self.assertGreaterEqual(_version_tuple(ceiling.group(1)), (2, 6, 3))


if __name__ == "__main__":
    unittest.main()
