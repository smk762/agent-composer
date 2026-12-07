import asyncio
import importlib
import os
import unittest
from unittest.mock import patch


class EcosystemConfigDefaultTests(unittest.TestCase):
    def test_default_is_empty_not_a_developer_home(self) -> None:
        from app import config

        env = {k: v for k, v in os.environ.items() if k != "ECOSYSTEM_CONFIG_PATH"}
        try:
            with patch.dict(os.environ, env, clear=True):
                importlib.reload(config)
                self.assertEqual(config.ECOSYSTEM_CONFIG_PATH, "")
        finally:
            importlib.reload(config)

    def test_unset_path_resolves_no_checkout_without_reading_files(self) -> None:
        from app.routers import repair

        with patch.object(repair, "ECOSYSTEM_CONFIG_PATH", ""), patch("pathlib.Path.read_text", return_value="repos: []\n") as read:
            self.assertIsNone(asyncio.run(repair._resolve_repo_path("agent-composer")))
            read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
