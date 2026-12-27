"""Unit tests for M3.5 Phase D (CPU MuJoCo D0 / D1 / D2 cross-diagnosis).

Verifies XML/meta audit (no rigid ground, no hard bottom), archived 20-step policy
replay parity (< 1e-4), D0 COM gravity impulse closure, D1 target/gain invariance
across dt, first-20ms D0/D1/D2 co-trajectory before first mud contact, and strict JSON.
"""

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
class TestM35PhaseD(unittest.TestCase):
    def test_xml_audit_and_policy_replay_parity(self) -> None:
        from mud_CPU_env.exp_d_mujoco import (
            DEFAULT_CKPT_PATH,
            DEFAULT_M3_CONTROL_NPZ,
            DEFAULT_META_PATH,
            DEFAULT_XML_PATH,
            audit_mujoco_model,
            check_archived_policy_replay_parity,
        )

        meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
        audit = audit_mujoco_model(DEFAULT_XML_PATH, meta)
        self.assertFalse(audit["rigid_ground_collision_enabled"])
        self.assertIsNone(audit["hard_bottom_z_m"])
        self.assertEqual(audit["num_hinge_joints"], 37)

        parity = check_archived_policy_replay_parity(DEFAULT_M3_CONTROL_NPZ, DEFAULT_CKPT_PATH, n_steps=20)
        self.assertTrue(parity["pass_1e4_threshold"])
        self.assertLess(parity["max_abs_action_err"], 1e-4)

    def test_d0_gravity_impulse_closure(self) -> None:
        from mud_CPU_env.exp_d_mujoco import run_d0_single

        s_coarse, _ = run_d0_single(dt_ms=1.25)
        s_fine, _ = run_d0_single(dt_ms=0.625)
        self.assertTrue(s_coarse["is_finite"] and s_fine["is_finite"])
        self.assertEqual(s_coarse["max_ncon"], 0)
        self.assertEqual(s_fine["max_ncon"], 0)
        # First-order O(dt) convergence of multi-body COM momentum under MuJoCo implicitfast
        rel_err = s_coarse["gravity_impulse_closure_err_Ns"] / abs(s_coarse["gravity_impulse_expected_Ns"])
        self.assertLess(rel_err, 5e-3)
        ratio = s_coarse["gravity_impulse_closure_err_Ns"] / max(s_fine["gravity_impulse_closure_err_Ns"], 1e-12)
        self.assertGreater(ratio, 1.8)
        self.assertLess(ratio, 2.2)

    def test_first_20ms_co_trajectory_and_d1_target_invariance(self) -> None:
        from mud_CPU_env.exp_d_mujoco import run_d0_single, run_d1_or_d2_single

        s0, tr0 = run_d0_single(dt_ms=2.5)
        m1a, tr1a = run_d1_or_d2_single("D1_fixed_action_mud", dt_ms=2.5, n_control_steps=2)
        m1b, tr1b = run_d1_or_d2_single("D1_fixed_action_mud", dt_ms=1.25, n_control_steps=2)
        m2, tr2 = run_d1_or_d2_single("D2_closed_loop_mud", dt_ms=2.5, n_control_steps=2)

        self.assertTrue(s0["is_finite"] and m1a.is_valid() and m1b.is_valid() and m2.is_valid())
        self.assertEqual(m1a.max_ncon, 0)
        self.assertEqual(m2.max_ncon, 0)
        self.assertLess(m2.step0_action_err_vs_m3, 1e-4)

        # D1 targets and gains must be bit-for-bit identical across dt
        np.testing.assert_allclose(tr1a["q_ref_isaac"], tr1b["q_ref_isaac"], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(tr1a["kp_lower"], tr1b["kp_lower"], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(tr1a["kd_lower"], tr1b["kd_lower"], rtol=0.0, atol=0.0)

        # First 20 ms (8 substeps at 2.5 ms): zero mud force -> D0, D1, D2 co-trajectory
        self.assertEqual(m1a.first_20ms_max_mud_force_N, 0.0)
        self.assertEqual(m2.first_20ms_max_mud_force_N, 0.0)
        np.testing.assert_allclose(tr0["foot_link_pos_w"], tr1a["foot_link_pos_w"][:8], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(tr0["foot_link_pos_w"], tr2["foot_link_pos_w"][:8], rtol=0.0, atol=1e-7)

        # Strict JSON check
        json.dumps(m2.to_dict(), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
