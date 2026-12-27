"""Standalone unit test for M3.8 R3 Part C real-trajectory frozen-step replay."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from mud_CPU_env.m38_c_replay import run_m38_c_real_trajectory_replay


class TestM38CReplay(unittest.TestCase):
    def test_real_trajectory_frozen_step_reduction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = run_m38_c_real_trajectory_replay(Path(td), dt_ms=0.625, duration_s=0.80)
            self.assertGreaterEqual(res["n_sampled_frames"], 20)
            self.assertGreater(res["n_airborne_frames"], 0)
            self.assertGreater(res["n_full_contact_frames"], 0)
            self.assertGreater(res["n_active_limit_frames"], 0)
            self.assertTrue(res["all_below_1e9_residual"])
            self.assertLess(res["max_E_J_factor_err"], 1e-13)
            self.assertLess(res["max_f6_v1_err"], 1e-11)
            self.assertLess(res["max_f6_f_err_N"], 1e-9)


if __name__ == "__main__":
    unittest.main()
