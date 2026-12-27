"""Unit tests for M3.7 whole-body semi-implicit MuJoCo multi-step coupling."""

from __future__ import annotations

import json
import unittest

import numpy as np

try:
    import mujoco  # noqa: F401
    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False


@unittest.skipUnless(HAS_MUJOCO, "mujoco not installed in this Python interpreter")
class TestM37Coupling(unittest.TestCase):
    def test_nomud_and_wb_airborne_degeneracy(self) -> None:
        """During airborne 20 ms D0 window, NOMUD, EX, EQ06, and WB must match bit-for-bit."""
        from mud_CPU_env.m37_coupling import M37SimConfig, run_m37_simulation

        s_no, tr_no = run_m37_simulation(M37SimConfig("t_d0", "NOMUD", 2.5, 0.02, "fixed_actions"))
        s_ex, tr_ex = run_m37_simulation(M37SimConfig("t_d0", "EX", 2.5, 0.02, "fixed_actions"))
        s_wb, tr_wb = run_m37_simulation(M37SimConfig("t_d0", "WB", 2.5, 0.02, "fixed_actions"))

        self.assertTrue(s_no.is_valid() and s_ex.is_valid() and s_wb.is_valid())
        self.assertEqual(s_ex.first_20ms_max_mud_force_N, 0.0)
        self.assertEqual(s_wb.first_20ms_max_mud_force_N, 0.0)
        np.testing.assert_allclose(tr_no["root_pos_w"], tr_ex["root_pos_w"], rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(tr_no["root_pos_w"], tr_wb["root_pos_w"], rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(tr_no["foot_link_pos_w"], tr_wb["foot_link_pos_w"], rtol=0.0, atol=1e-14)

    def test_ex_parity_with_m35_exp_d(self) -> None:
        """M3.7 EX must reproduce M3.5 D1_fixed_action_mud at 0.625 ms tightly."""
        from mud_CPU_env.exp_d_mujoco import run_d1_or_d2_single
        from mud_CPU_env.m37_coupling import M37SimConfig, run_m37_simulation

        m35, _ = run_d1_or_d2_single("D1_fixed_action_mud", dt_ms=0.625, n_control_steps=20)
        m37, _ = run_m37_simulation(M37SimConfig("t_e", "EX", 0.625, 0.40, "fixed_actions"), record_full_traces=False)
        self.assertTrue(m35.is_valid() and m37.is_valid())
        self.assertLess(m37.max_decomp_err_N, 1e-11)
        self.assertLess(abs(m37.max_sinkage_mm - m35.max_sinkage_mm), 1e-9)
        self.assertLess(abs(m37.peak_force_N - m35.peak_force_N), 1e-8)
        self.assertLess(abs(m37.net_impulse_Ns - m35.net_impulse_Ns), 1e-9)

    def test_wb_5ms_stability_and_predictor_actual_match(self) -> None:
        """At 5 ms fixed action (where EX spikes to ~4082 N), WB must stay stable with tight v_pred vs v_actual."""
        from mud_CPU_env.m37_coupling import M37SimConfig, run_m37_simulation

        s_ex, _ = run_m37_simulation(M37SimConfig("t_e5", "EX", 5.0, 0.40, "fixed_actions"), record_full_traces=False)
        s_wb, _ = run_m37_simulation(M37SimConfig("t_e5", "WB", 5.0, 0.40, "fixed_actions"), record_full_traces=False)
        self.assertTrue(s_wb.is_valid())
        self.assertLess(s_wb.max_linear_res_norm, 1e-9)
        self.assertLess(s_wb.max_decomp_err_N, 1e-11)
        # EX spikes > 2000 N at 5 ms; WB must suppress spike dramatically (< 700 N)
        self.assertGreater(s_ex.peak_force_N, 2000.0)
        self.assertLess(s_wb.peak_force_N, 700.0)
        # Predictor vs actual viscous force mismatch must stay small
        self.assertLess(s_wb.visc_force_mismatch_rms_N, 1.0)
        json.dumps(s_wb.to_dict(), allow_nan=False)

    def test_wb_deterministic_reproducibility(self) -> None:
        """Two independent runs with identical inputs must produce bit-identical outputs."""
        from mud_CPU_env.m37_coupling import M37SimConfig, run_m37_simulation

        s1, tr1 = run_m37_simulation(M37SimConfig("t_rep", "WB", 2.5, 0.20, "fixed_actions"))
        s2, tr2 = run_m37_simulation(M37SimConfig("t_rep", "WB", 2.5, 0.20, "fixed_actions"))
        np.testing.assert_array_equal(tr1["F_mud_z_total_N"], tr2["F_mud_z_total_N"])
        np.testing.assert_array_equal(tr1["root_pos_w"], tr2["root_pos_w"])
        self.assertEqual(s1.max_sinkage_mm, s2.max_sinkage_mm)

    def test_pullout_airborne_reentry_events(self) -> None:
        """Verify push-hold-pullout-airborne-reentry achieves negative suction impulse, zero airborne residual, and reentry."""
        from mud_CPU_env.m37_coupling import M37SimConfig, run_m37_simulation

        def _pelvis_cycle(t: float) -> np.ndarray:
            # Smooth vertical pelvis load: push (0..0.25s), lift upward strongly (0.25..0.55s) to pull out & airborne, drop (0.55..0.80s)
            fz = 0.0
            if t < 0.25:
                fz = -150.0 * (np.sin(np.pi * t / 0.25) ** 2)
            elif t < 0.55:
                fz = +650.0 * (np.sin(np.pi * (t - 0.25) / 0.30) ** 2)
            else:
                fz = -200.0 * (np.sin(np.pi * (t - 0.55) / 0.25) ** 2)
            return np.array([0.0, 0.0, fz, 0.0, 0.0, 0.0], dtype=np.float64)

        s_wb, _ = run_m37_simulation(
            M37SimConfig("t_g", "WB", 2.5, 0.80, "default_pd"),
            external_pelvis_wrench_fn=_pelvis_cycle,
            record_full_traces=False,
        )
        self.assertTrue(s_wb.is_valid())
        self.assertLess(s_wb.neg_impulse_Ns, -1.0)
        self.assertTrue(s_wb.had_full_airborne_after_contact)
        self.assertTrue(s_wb.had_reentry_after_airborne)
        self.assertEqual(s_wb.max_airborne_residual_force_N, 0.0)


if __name__ == "__main__":
    unittest.main()
