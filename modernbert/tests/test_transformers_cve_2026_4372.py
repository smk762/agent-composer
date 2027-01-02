"""CVE-2026-4372 (GHSA-29pf-2h5f-8g72): transformers 4.56.0 through 5.2.x executes untrusted
code via _attn_implementation_internal even when trust_remote_code=False.

modernbert/requirements.txt must pin transformers>=5.3.0 and a compatible huggingface-hub
(>=1.3.0,<2.0 for transformers 5.3.0).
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


class TransformersCve20264372Tests(unittest.TestCase):
    def test_requirements_pin_patched_transformers(self) -> None:
        spec = _req_spec("transformers")
        self.assertRegex(spec, r"^transformers(==|>=|~=)")
        self.assertGreaterEqual(_version_tuple(spec), (5, 3, 0))
        if "==" not in spec.split("[", 1)[0]:
            ceiling = re.search(r"<\s*(\d+\.\d+\.\d+)", spec)
            if ceiling:
                self.assertGreaterEqual(_version_tuple(ceiling.group(1)), (5, 3, 0))

    def test_requirements_pin_compatible_huggingface_hub(self) -> None:
        spec = _req_spec("huggingface-hub")
        self.assertRegex(spec, r"^huggingface-hub(==|>=|~=)")
        ver = _version_tuple(spec)
        self.assertGreaterEqual(ver, (1, 3, 0))
        self.assertLess(ver, (2, 0, 0))


if __name__ == "__main__":
    unittest.main()
