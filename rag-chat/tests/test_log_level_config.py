"""Tests for LOG_LEVEL environment variable validation in app.config."""

import importlib
import os
import unittest
from unittest.mock import patch


class LogLevelConfigTests(unittest.TestCase):
    def _reload(self, log_level: str | None) -> None:
        from app import config

        self.addCleanup(lambda: importlib.reload(config))
        env = dict(os.environ)
        if log_level is None:
            env.pop("LOG_LEVEL", None)
        else:
            env["LOG_LEVEL"] = log_level

        with patch.dict(os.environ, env, clear=True):
            importlib.reload(config)
        return config

    def test_invalid_log_level_falls_back_to_info_with_warning(self) -> None:
        with self.assertLogs("rag-chat", level="WARNING") as cm:
            cfg = self._reload("WARN_ING")

        self.assertEqual(cfg.LOG_LEVEL, "INFO")
        self.assertTrue(
            any("LOG_LEVEL='WARN_ING' is not a valid log level; falling back to INFO" in msg for msg in cm.output),
            f"Expected warning about invalid LOG_LEVEL, got: {cm.output}",
        )

    def test_typo_verbose_falls_back_to_info_with_warning(self) -> None:
        with self.assertLogs("rag-chat", level="WARNING") as cm:
            cfg = self._reload("VERBOSE")

        self.assertEqual(cfg.LOG_LEVEL, "INFO")
        self.assertTrue(
            any("LOG_LEVEL='VERBOSE' is not a valid log level; falling back to INFO" in msg for msg in cm.output),
            f"Expected warning about invalid LOG_LEVEL, got: {cm.output}",
        )

    def test_valid_log_level_is_accepted_case_insensitively(self) -> None:
        cfg = self._reload("debug")
        self.assertEqual(cfg.LOG_LEVEL, "DEBUG")

    def test_default_log_level_is_info(self) -> None:
        cfg = self._reload(None)
        self.assertEqual(cfg.LOG_LEVEL, "INFO")


if __name__ == "__main__":
    unittest.main()
