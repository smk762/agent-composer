"""#95: the host's Argus suite file never reaches the tests (tests/conftest.py for pytest,
the CI workflow's env for unittest)."""

import os
import unittest


class SuiteFileOffTest(unittest.TestCase):
    def test_the_host_suite_file_is_not_read(self) -> None:
        from argus_cortex import settings

        self.assertEqual(os.environ.get("ARGUS_ENV_FILE"), "off")
        self.assertEqual(settings.get("ARGUS_SUITE_FILE_PROBE_95", "default"), "default")
