"""gpu-tenant.yaml (argus-iris) matches rag-chat's resident gateway.

argus-cortex validates the schema in CI (the gpu-tenant job); this checks what the schema
can't: each argus-http resident is one the gateway serves, at the gateway's paths.
"""

import ast
import typing
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from app import config, gpu_lease
from app.routers import runtime

MANIFEST = Path(__file__).resolve().parents[2] / "gpu-tenant.yaml"
GATEWAY = "/api/runtime/residents/"


def lease_kinds(source: str, filename: str = "<src>") -> set[str]:
    """Every literal ``kind=`` an ``ollama_lease(...)`` call in *source* passes. A call
    whose kind isn't a string literal fails: the manifest check can't see it. So does a call
    with no ``kind=`` keyword (``kind`` is keyword-only, so it is either missing or hidden in
    a ``**`` expansion)."""
    kinds = set()
    for node in ast.walk(ast.parse(source, filename)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name != "ollama_lease":
            continue
        kind = next((kw.value for kw in node.keywords if kw.arg == "kind"), None)
        if not (isinstance(kind, ast.Constant) and isinstance(kind.value, str)):
            raise AssertionError(f"{filename}:{node.lineno}: ollama_lease needs a string literal kind=")
        kinds.add(kind.value)
    return kinds


@unittest.skipUnless(MANIFEST.exists(), "gpu-tenant.yaml is in the repo checkout, not the image")
class GpuTenantManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
        cls.http = {r["name"]: r for r in cls.manifest["residents"] if r["adapter"] == "argus-http"}

    def test_every_local_sidecar_is_listed(self) -> None:
        # As compose configures dragon: no gateway-only extras. Voice engines are argus-echo's
        # residents (#81), so neither the gateway nor this manifest lists them.
        with patch.object(runtime, "RUNTIME_EXTRA_RESIDENTS", {}):
            local = set(runtime._residents())
        self.assertEqual(set(self.http), local)

    def test_argus_http_residents_go_through_the_gateway(self) -> None:
        actions = set(typing.get_args(runtime.ResidentAction))
        for name, r in self.http.items():
            with self.subTest(resident=name):
                self.assertTrue(r["base_url"].endswith(GATEWAY + name), r["base_url"])
                self.assertEqual(r.get("health_path", "/health"), "/health")
                # rag-chat adds ARGUS_ADMIN_TOKEN; the caller's Bearer is a rag-chat API key.
                self.assertFalse(r.get("admin_auth", False))
                for field in ("unload_path", "evict_path", "warm_path"):
                    if r.get(field):
                        self.assertIn(r[field].removeprefix("/admin/"), actions, field)
                self.assertEqual(r["unload_path"], "/admin/unload")

    def test_lease_kinds_match_the_code(self) -> None:
        """Every kind= an ollama_lease call (rag-chat and rag-ingest) passes, plus the voice
        proxy's XTTS kind, is declared, and vice versa."""
        used = {config.XTTS_LEASE_KIND}
        for app_dir in (MANIFEST.parent / "rag-chat" / "app", MANIFEST.parent / "rag-ingest" / "app"):
            for src in app_dir.rglob("*.py"):
                used |= lease_kinds(src.read_text(encoding="utf-8"), str(src))
        declared = {k["kind"] for k in self.manifest["kinds"]}
        self.assertEqual(used, declared)

    # pack-agent-composer-785fcf5160
    def test_lease_kinds_sees_past_nested_calls_and_rejects_dynamic_kinds(self) -> None:
        src = 'async def f():\n    async with gpu_lease.ollama_lease(pick(m), kind="embed-x", priority=p()):\n        pass\n'
        self.assertEqual(lease_kinds(src), {"embed-x"})
        with self.assertRaisesRegex(AssertionError, "string literal"):
            lease_kinds('ollama_lease(m, kind=KIND, priority="batch")\n')

    # pack-agent-composer-212a09a47d
    def test_lease_kinds_rejects_a_kind_it_cannot_see(self) -> None:
        for src in ('ollama_lease(**opts)\n', 'ollama_lease(m, **{"kind": "chat", "priority": "batch"})\n',
                    'gpu_lease.ollama_lease(m, "chat", "batch")\n'):
            with self.subTest(src=src), self.assertRaisesRegex(AssertionError, "string literal kind="):
                lease_kinds(src)

    def test_kind_footprints_match_the_lease_tables(self) -> None:
        """A kind's vram_mb/model_mb are what ollama_lease sends for its target model (#50)."""
        for k in self.manifest["kinds"]:
            if not k["target"].startswith("ollama:"):
                continue
            model = k["target"].removeprefix("ollama:")
            with self.subTest(kind=k["kind"]):
                self.assertEqual(k["vram_mb"], gpu_lease.vram_mb(model))
                self.assertEqual(k.get("model_mb"), gpu_lease.model_mb(model))
                self.assertIsNotNone(k.get("model_mb"), "declare the weights so iris can reuse a loaded model")

    def test_xtts_kind_matches_what_the_voice_proxy_sends(self) -> None:
        (k,) = [k for k in self.manifest["kinds"] if k["kind"] == config.XTTS_LEASE_KIND]
        self.assertEqual(k["target"], "xtts")
        self.assertEqual((k["vram_mb"], k["model_mb"]), (config.XTTS_LEASE_VRAM_MB, config.XTTS_LEASE_MODEL_MB))

    def test_singguard_is_not_composers(self) -> None:
        # /api/guard/check proxies to argus-retina's SingGuard, its own tenant: no guard kind or resident here.
        self.assertNotIn("guard", {k["kind"] for k in self.manifest["kinds"]})
        for r in self.manifest["residents"]:
            self.assertNotIn("singguard", (r["name"] + r.get("target", "")).lower())

    def test_qwen_tts_is_not_composers(self) -> None:
        # Qwen TTS is argus-echo's (argus-echo-qwen), its own tenant: the old tts sidecar is gone.
        self.assertNotIn("tts", {r["name"] for r in self.manifest["residents"]})

if __name__ == "__main__":
    unittest.main()
