"""Regression coverage for the GB10 unified-memory preflight."""
import os
import subprocess
import unittest
from unittest.mock import patch

from solokv import plan


class SparkProbeTests(unittest.TestCase):
    def probe(self, smi, cuda, ram=30, **env):
        with patch.dict(os.environ, env, clear=True), \
             patch.object(plan.shutil, "which", return_value="nvidia-smi"), \
             patch.object(plan, "_query_ram_avail_gib", return_value=ram), \
             patch.object(subprocess, "run", side_effect=[
                 subprocess.CompletedProcess([], 0, smi), cuda,
             ]) as run:
            hw = plan.probe_hardware()
            self.assertEqual(run.call_count, 2 if cuda else 1)
            return hw

    def test_unified_budget(self):
        cuda = subprocess.CompletedProcess([], 0, "34359738368 137438953472")
        hw = self.probe("[N/A], [N/A], NVIDIA GB10", cuda)
        self.assertTrue(hw.unified_memory)
        self.assertEqual((hw.gpu_free_gib, hw.gpu_total_gib), (30, 128))
        model = plan.ModelInfo("mock", 10, 4, 32768, False, "test")
        with patch.object(plan, "load_model_info", return_value=model):
            fit = plan.plan_serve("mock", hw=hw, tier_rows={"fp8": 2256})
            self.assertLessEqual(fit.measured["budget_gib"], 24)
            model.gpu_weight_gib = 26
            with self.assertRaisesRegex(plan.InsufficientMemoryError, "unified memory"):
                plan.plan_serve("mock", hw=hw, allow_offload=True, tier_rows={"fp8": 2256})

    def test_cap(self):
        cuda = subprocess.CompletedProcess([], 0, "34359738368 137438953472")
        hw = self.probe("N/A, N/A, NVIDIA GB10", cuda, SOLOKV_VRAM_CAP_GIB="16")
        self.assertEqual((hw.gpu_free_gib, hw.gpu_total_gib, hw.gpu_real_total_gib), (16, 16, 128))

    def test_failed_cuda_query(self):
        for result in (subprocess.TimeoutExpired("python", 15),
                       subprocess.CompletedProcess([], 0, "bad data"),
                       subprocess.CompletedProcess([], 0, "100 10")):
            hw = self.probe("[N/A], [N/A], NVIDIA GB10", result, SOLOKV_VRAM_CAP_GIB="16")
            self.assertIsNone(hw.gpu_free_gib)

    def test_discrete_gpu(self):
        hw = self.probe("8192, 16384, NVIDIA RTX 5080", None)
        self.assertEqual((hw.gpu_free_gib, hw.gpu_total_gib), (8, 16))
        self.assertFalse(hw.unified_memory)
        self.assertIsNone(self.probe("[N/A], [N/A], unknown", None).gpu_free_gib)


if __name__ == "__main__":
    unittest.main()
