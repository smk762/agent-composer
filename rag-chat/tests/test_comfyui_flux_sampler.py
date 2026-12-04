"""Flux checkpoints get a Flux sampler graph, not SDXL's cfg 7.5 + negative prompt. No network."""

import unittest

from app.providers import comfyui


# pack-agent-composer-6813530100
class ComfyUIFluxSamplerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.provider = comfyui.ComfyUIProvider()

    def _wf(self, model: str) -> dict:
        return self.provider._build_txt2img_workflow("a cat", "blurry", 512, 512, model, seed=1)

    def test_flux_dev_runs_at_cfg_1_with_flux_guidance(self) -> None:
        wf = self._wf("flux-dev")
        ks = wf["5"]["inputs"]
        self.assertEqual(ks["cfg"], 1.0)
        guidance = wf[ks["positive"][0]]
        self.assertEqual(guidance["class_type"], "FluxGuidance")
        self.assertEqual(guidance["inputs"]["conditioning"], ["2", 0])
        self.assertAlmostEqual(guidance["inputs"]["guidance"], 3.5)
        self.assertEqual(wf[ks["negative"][0]]["inputs"]["text"], "")

    def test_flux_schnell_runs_few_steps_at_cfg_1(self) -> None:
        ks = self._wf("flux-schnell")["5"]["inputs"]
        self.assertEqual(ks["cfg"], 1.0)
        self.assertLessEqual(ks["steps"], 4)

    def test_sdxl_keeps_cfg_and_negative_prompt(self) -> None:
        wf = self._wf("stable-diffusion-xl")
        ks = wf["5"]["inputs"]
        self.assertEqual(ks["cfg"], 7.5)
        self.assertEqual(ks["positive"], ["2", 0])
        self.assertEqual(wf["3"]["inputs"]["text"], "blurry")
        self.assertNotIn("8", wf)


if __name__ == "__main__":
    unittest.main()
