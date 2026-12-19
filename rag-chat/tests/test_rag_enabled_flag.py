import importlib
import os
import unittest
from unittest.mock import patch


class RagEnabledFlagTests(unittest.TestCase):
    def _reload_with(self, value: str | None) -> bool:
        from app import config

        env = {k: v for k, v in os.environ.items() if k != "RAG_ENABLED"}
        if value is not None:
            env["RAG_ENABLED"] = value
        try:
            with patch.dict(os.environ, env, clear=True):
                importlib.reload(config)
                return config.RAG_ENABLED
        finally:
            importlib.reload(config)

    def test_unset_defaults_to_enabled(self) -> None:
        self.assertTrue(self._reload_with(None))

    def test_literal_one_is_enabled(self) -> None:
        self.assertTrue(self._reload_with("1"))

    def test_true_yes_on_are_enabled(self) -> None:
        for value in ("true", "TRUE", "yes", "on", " true "):
            with self.subTest(value=value):
                self.assertTrue(self._reload_with(value))

    def test_zero_false_no_off_disable(self) -> None:
        for value in ("0", "false", "no", "off", ""):
            with self.subTest(value=value):
                self.assertFalse(self._reload_with(value))


if __name__ == "__main__":
    unittest.main()
