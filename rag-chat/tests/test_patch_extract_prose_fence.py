"""``_prose`` must not yield a fence line once its elements are joined.

An element that does not itself start with ``` can still contain a splitlines break, or
leading whitespace, so the joined text has a physical line that does. Property tests that
wrap a diff in this prose assume that does not happen.
"""

import unittest
from unittest.mock import patch

import conftest  # noqa: F401  hypothesis profiles (unittest does not load conftest.py itself)
from hypothesis import HealthCheck, find, settings
from hypothesis import strategies as st
from hypothesis.errors import NoSuchExample, Unsatisfiable

from test_patch_extract_properties import _prose

# None of these start with ```, so an element-level startswith filter lets them through.
# After joining, splitlines() yields a line whose lstrip starts with ```.
OFFENDERS = [
    " ```",
    "\t```",
    "   ```diff",
    "see\n```",
    "see\r```",
    "a\u2028```",
    "b\x0c```",
    "c\v```",
    "d\x1c```",
    "e\x85```",
    "f\u2029```",
]


def _has_physical_fence(text: str) -> bool:
    return any(line.lstrip().startswith("```") for line in text.splitlines())


class ProseFenceContract(unittest.TestCase):
    def test_joined_prose_has_no_physical_fence_line(self) -> None:
        # pack-agent-composer-7931fa59aa: an empty OFFENDERS list or a strategy that cannot
        # produce a value must fail the test, not return as if the contract held. A known
        # fence line is the positive control that the predicate can still see one.
        self.assertTrue(OFFENDERS)
        self.assertTrue(_has_physical_fence("see\n```diff"))
        try:
            bad = find(
                _prose(st.sampled_from(OFFENDERS)),
                _has_physical_fence,
                settings=settings(
                    max_examples=200,
                    database=None,
                    deadline=None,
                    derandomize=True,
                    suppress_health_check=[HealthCheck.filter_too_much, HealthCheck.too_slow],
                ),
            )
        except NoSuchExample:
            return
        self.fail(f"prose contained a fence line: {bad!r}")

    def test_unsatisfiable_strategy_is_not_treated_as_success(self) -> None:
        with patch(__name__ + ".find", side_effect=Unsatisfiable):
            with self.assertRaises(Unsatisfiable):
                self.test_joined_prose_has_no_physical_fence_line()
