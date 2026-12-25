"""Provider resolution: deterministic default, stored settings can't break it, real type checks."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest import mock

from app.providers import registry
from app.providers.base import BaseProvider, Capability, ImageProvider


class _Image(ImageProvider):
    name = "fake-image"
    capabilities = [Capability.IMAGE_GENERATE, Capability.VIDEO_GENERATE]

    def __init__(self, api_key: Optional[str] = None, **kwargs):
        self.api_key = api_key
        self.settings = kwargs

    async def validate_config(self):
        return True

    async def generate_image(self, prompt, **kw):
        raise NotImplementedError


class _FakeDB:
    def __init__(self, rows):
        self.rows = rows
        self.stmts = []

    async def execute(self, stmt):
        self.stmts.append(stmt)
        return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: list(self.rows)))


def _row(**kw):
    base = dict(provider_name="fake-image", encrypted_api_key=None, settings_json=None, enabled=True)
    base.update(kw)
    return SimpleNamespace(**base)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict(registry._PROVIDER_CLASSES, {"fake-image": _Image}, clear=True)
        p.start()
        self.addCleanup(p.stop)

    def test_settings_api_key_does_not_crash_instantiation(self):
        db = _FakeDB([_row(settings_json=json.dumps({"api_key": "x", "region": "eu"}))])
        p = asyncio.run(registry.ProviderRegistry.get_provider(db, "u", Capability.IMAGE_GENERATE))
        self.assertIsNone(p.api_key)
        self.assertEqual(p.settings, {"region": "eu"})

    def test_stored_settings_cannot_choose_the_host(self):
        # pack-agent-composer-e62560e664: any user could point ComfyUI requests at an internal host.
        from app.providers import comfyui

        for key in ("comfyui_url", "base_url", "HOST", "api_endpoint", "proxy"):
            with self.subTest(key=key):
                db = _FakeDB([_row(settings_json=json.dumps({key: "http://169.254.169.254", "region": "eu"}))])
                p = asyncio.run(registry.ProviderRegistry.get_provider(db, "u", Capability.IMAGE_GENERATE))
                self.assertEqual(p.settings, {"region": "eu"})
        with mock.patch.dict(registry._PROVIDER_CLASSES, {"comfyui": comfyui.ComfyUIProvider}):
            db = _FakeDB([_row(provider_name="comfyui", settings_json='{"comfyui_url": "http://169.254.169.254"}')])
            p = asyncio.run(registry.ProviderRegistry.get_provider(db, "u", Capability.IMAGE_GENERATE))
        self.assertEqual(p.base_url, comfyui._COMFYUI_URL)

    def test_saving_or_testing_an_endpoint_setting_never_reaches_it(self):
        from fastapi import HTTPException

        from app.models.schemas import AuthContext, ProviderConfigCreate
        from app.routers import providers

        user = AuthContext(user_id="u", via="apikey")
        db = _FakeDB([])
        with self.assertRaises(HTTPException) as cm:
            asyncio.run(providers.configure_provider(
                "fake-image", ProviderConfigCreate(settings={"comfyui_url": "http://10.0.0.1"}), user, db))
        self.assertEqual(cm.exception.status_code, 422)
        self.assertEqual(db.stmts, [])

        built = []

        class Spy(_Image):
            def __init__(self, api_key=None, **kwargs):
                built.append(kwargs)

        row = _row(encrypted_api_key="k", settings_json='{"comfyui_url": "http://10.0.0.1", "region": "eu"}')

        async def execute(stmt):
            return SimpleNamespace(scalar_one_or_none=lambda: row)

        with mock.patch.dict(registry._PROVIDER_CLASSES, {"fake-image": Spy}), \
                mock.patch("app.providers._crypto.decrypt_value", return_value="secret"):
            r = asyncio.run(providers.test_provider("fake-image", user, SimpleNamespace(execute=execute)))
        self.assertEqual((r["ok"], built), (True, [{"region": "eu"}]))

    def test_default_selection_query_is_ordered(self):
        db = _FakeDB([_row()])
        asyncio.run(registry.ProviderRegistry.get_provider(db, "u", Capability.IMAGE_GENERATE))
        self.assertIn("ORDER BY", str(db.stmts[0]).upper())

    def test_wrong_provider_type_is_an_error_even_without_asserts(self):
        db = _FakeDB([_row()])
        with mock.patch.object(registry, "VideoProvider", type("V", (BaseProvider,), {})):
            with self.assertRaises(LookupError):
                asyncio.run(registry.ProviderRegistry.get_video_provider(db, "u"))


if __name__ == "__main__":
    unittest.main()
