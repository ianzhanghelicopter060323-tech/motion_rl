"""Unit tests for M3.6 A-F whole-body semi-implicit linear viscous solver."""

from __future__ import annotations

import json
import unittest

import numpy as np

from mud_CPU_env.m36_solver import solve_whole_body_viscous_step
from mud_CPU_env.metrics import sanitize_json_value

try:
    import mujoco  # noqa: F401
    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False


class TestM36WholeBodySolver(unittest.TestCase):
    def test_a_analytic_backward_euler_and_zero_damping(self) -> None:
        from mud_CPU_env.m36_experiments import run_m36_exp_a

        res = run_m36_exp_a()
        self.assertTrue(res["pass"])
        self.assertLess(res["max_be_abs_err"], 1e-13)
        self.assertLess(res["max_norm_lin_res"], 1e-9)
        self.assertLess(res["max_mom_res_Ns"], 1e-12)
        # Strict JSON serialization
        json.dumps(sanitize_json_value(res), allow_nan=False)

    def test_b_m35_c_independent_parity(self) -> None:
        from mud_CPU_env.m36_experiments import run_m36_exp_b

        res = run_m36_exp_b(dt_ms_list=(5.0, 1.25, 0.3125))
        self.assertTrue(res["pass"])
        self.assertLess(res["max_v1_diff"], 1e-11)
        self.assertLess(res["max_F_applied_diff_N"], 1e-9)
        self.assertLess(res["max_tau_pitch_diff_Nm"], 1e-10)
        self.assertLess(res["max_tau_roll_diff_Nm"], 1e-10)

    def test_f_invalid_inputs_strictly_rejected(self) -> None:
        M = np.eye(3)
        v = np.zeros(3)
        J = np.ones((2, 3))
        c = np.array([1.0, 2.0])
        Q = np.zeros(3)

        with self.assertRaises(ValueError):
            solve_whole_body_viscous_step(M, v, 0.0, J, c, Q)
        with self.assertRaises(ValueError):
            solve_whole_body_viscous_step(M, v, -1e-3, J, c, Q)
        with self.assertRaises(ValueError):
            solve_whole_body_viscous_step(M, v, 1e-3, J, np.array([1.0, -0.1]), Q)
        with self.assertRaises(ValueError):
            solve_whole_body_viscous_step(np.diag([1.0, -1.0, 1.0]), v, 1e-3, J, c, Q)
        with self.assertRaises(ValueError):
            solve_whole_body_viscous_step(np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), v, 1e-3, J, c, Q)
        with self.assertRaises(ValueError):
            solve_whole_body_viscous_step(M, np.array([0.0, np.nan, 0.0]), 1e-3, J, c, Q)
        with self.assertRaises(ValueError):
            solve_whole_body_viscous_step(M, v, 1e-3, np.ones((2, 4)), c, Q)
        # Intermediate overflow (J^T C J -> inf) must raise ValueError instead of returning NaN residual
        with self.assertRaises(ValueError):
            solve_whole_body_viscous_step(
                np.array([[1.0]]), np.array([1.0]), 0.005, np.array([[1e200]]), np.array([2.0]), np.array([0.0])
            )

    @unittest.skipUnless(HAS_MUJOCO, "mujoco not installed in this Python interpreter")
    def test_f_mujoco_extractor_invalid_inputs_rejected(self) -> None:
        from dataclasses import replace
        import mujoco as mj
        from mud_GPU_env.params import TABLE_S1_VERTICAL, UnresolvedAssumptions
        from mud_CPU_env.exp_d_mujoco import DEFAULT_XML_PATH
        from mud_CPU_env.m36_mujoco_extract import extract_g1_linearization

        model = mj.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
        data = mj.MjData(model)
        mj.mj_forward(model, data)

        # 1. NaN mud_surface_z
        with self.assertRaises(ValueError):
            extract_g1_linearization(model, data, mud_surface_z=float("nan"))
        # 2. NaN qvel
        with self.assertRaises(ValueError):
            extract_g1_linearization(model, data, qvel=np.full(model.nv, np.nan))
        # 3. All-zero floating-base quaternion
        qp_zero_quat = data.qpos.copy()
        qp_zero_quat[3:7] = 0.0
        with self.assertRaises(ValueError):
            extract_g1_linearization(model, data, qpos=qp_zero_quat)
        # 4. Invalid Lc and eta_inf
        with self.assertRaises(ValueError):
            extract_g1_linearization(model, data, assumptions=UnresolvedAssumptions(Lc=0.0, Tr=1.0, nu=0.02))
        with self.assertRaises(ValueError):
            extract_g1_linearization(model, data, assumptions=UnresolvedAssumptions(Lc=float("nan"), Tr=1.0, nu=0.02))
        with self.assertRaises(ValueError):
            extract_g1_linearization(model, data, params=replace(TABLE_S1_VERTICAL[25], eta_inf=-1.0))
        with self.assertRaises(ValueError):
            extract_g1_linearization(model, data, params=replace(TABLE_S1_VERTICAL[25], eta_inf=float("nan")))
        # 5. Model missing required foot body names (mj_name2id == -1 must never reach mj_jac)
        dummy_model = mj.MjModel.from_xml_string("<mujoco><worldbody><body name='box'><freejoint/><geom type='box' size='0.1 0.1 0.1'/></body></worldbody></mujoco>")
        dummy_data = mj.MjData(dummy_model)
        with self.assertRaises(ValueError):
            extract_g1_linearization(dummy_model, dummy_data)

    def test_f_counterexample_external_work_can_increase_ke(self) -> None:
        res = solve_whole_body_viscous_step(
            M=np.array([[1.0]]), v=np.array([0.0]), h=0.005, J=np.array([[1.0]]), c=np.array([10.0]), Q_other=np.array([100.0])
        )
        self.assertGreater(res.delta_kinetic_energy_J, 0.0)
        self.assertGreater(res.viscous_dissipation_energy_J, 0.0)

    @unittest.skipUnless(HAS_MUJOCO, "mujoco not installed in this Python interpreter")
    def test_c_d_e_f_g1_mujoco_whole_body(self) -> None:
        from mud_CPU_env.m36_experiments import run_m36_exp_c_and_d, run_m36_exp_e_and_f

        exp_c, exp_d = run_m36_exp_c_and_d()
        self.assertTrue(exp_c["pass"])
        self.assertTrue(exp_d["pass"])
        self.assertLess(exp_d["max_fd_err"], 1e-7)
        self.assertLess(exp_d["max_vel_err_mps"], 1e-12)
        self.assertLess(exp_d["max_com_map_err"], 1e-12)

        exp_e, exp_f = run_m36_exp_e_and_f(dt_ms_list=(5.0, 0.625, 0.078125))
        self.assertTrue(exp_e["pass"])
        self.assertTrue(exp_f["pass"])
        self.assertLess(exp_e["max_ref_v1_diff"], 1e-12)
        self.assertGreater(exp_e["left_only_5ms_right_foot_dvz_mps"], 1e-6)
        self.assertGreater(exp_e["right_only_5ms_left_foot_dvz_mps"], 1e-6)
        self.assertLess(exp_f["max_norm_lin_res"], 1e-9)
        self.assertLess(exp_f["max_virtual_work_err"], 1e-11)
        json.dumps(sanitize_json_value({"c": exp_c, "d": exp_d, "e": exp_e, "f": exp_f}), allow_nan=False)

    @unittest.skipUnless(HAS_MUJOCO, "mujoco not installed in this Python interpreter")
    def test_e_single_dt_without_5ms_returns_none_fields(self) -> None:
        from mud_CPU_env.m36_experiments import run_m36_exp_e_and_f

        exp_e, exp_f = run_m36_exp_e_and_f([0.625])
        self.assertTrue(exp_e["pass"])
        self.assertTrue(exp_f["pass"])
        self.assertEqual(exp_e["n_cases"], 5)
        self.assertIsNone(exp_e["left_only_5ms_right_foot_dvz_mps"])
        self.assertIsNone(exp_e["right_only_5ms_left_foot_dvz_mps"])
        json.dumps(sanitize_json_value({"e": exp_e, "f": exp_f}), allow_nan=False)


if __name__ == "__main__":
    unittest.main()
