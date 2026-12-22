"""CVE-2025-54121: starlette before 0.47.2 blocks the event loop on large multipart uploads.

FastAPI 0.115.6 depends on starlette<0.42, so pip installs the vulnerable 0.41.3.
requirements.txt must pin a patched starlette and a FastAPI that allows it.
"""

import re
import unittest
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements.txt"

_PINNED = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?P<op>==|>=|~=|!=|<=|<|>|\[)")


def _req_spec(name: str) -> str:
    for raw in REQUIREMENTS.read_text().splitlines():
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


class StarletteCve202554121Tests(unittest.TestCase):
    def test_requirements_pin_patched_starlette(self) -> None:
        spec = _req_spec("starlette")
        # Exact pin or lower bound must be the patched release. A ceiling below
        # 0.47.2 (starlette>=0.40,<0.42) would still install the vulnerable line.
        self.assertRegex(spec, r"^starlette(==|>=|~=)")
        self.assertGreaterEqual(_version_tuple(spec), (0, 47, 2))
        if "==" not in spec.split("[", 1)[0]:
            ceiling = re.search(r"<\s*(\d+\.\d+\.\d+)", spec)
            if ceiling:
                self.assertGreaterEqual(_version_tuple(ceiling.group(1)), (0, 47, 2))

    def test_requirements_pin_fastapi_compatible_with_patched_starlette(self) -> None:
        # 0.115.x requires starlette<0.42, which cannot satisfy the pin above.
        spec = _req_spec("fastapi")
        self.assertGreaterEqual(_version_tuple(spec), (0, 116, 1))

    def test_installed_starlette_is_patched(self) -> None:
        import starlette

        self.assertGreaterEqual(_version_tuple(starlette.__version__), (0, 47, 2))


if __name__ == "__main__":
    unittest.main()
