"""Unit & regression tests for M3.8 (Parts A, B, C, D, E, F) — located under src/mud_CPU_env/tests/."""

from __future__ import annotations

import json
import unittest

import mujoco
import numpy as np
import torch

from mud_CPU_env.exp_d_mujoco import DEFAULT_META_PATH, DEFAULT_XML_PATH
from mud_CPU_env.m36_mujoco_extract import extract_g1_linearization
from mud_CPU_env.m37_coupling import M37RunSummary, _build_implicitfast_damping_diag
from mud_CPU_env.m37_experiments import _init_default_standing
from mud_CPU_env.m38_part_b import (
    analyze_exp_g_phases_var_dt,
    enforce_wb_variant_iteration_gate,
    run_m38_b_candidate,
    run_pure_damping_analytical_tests,
    solve_theta_viscous_step,
)
from mud_CPU_env.m38_part_c import (
    extract_foot6d_factors,
    solve_algebraic_svd_6d,
    solve_direct_43,
    solve_foot6d_rigid,
    solve_woodbury_16,
)
from mud_CPU_env.m38_part_e_f import (
    BatchedMudSolverState,
    batched_solve_direct_43,
    batched_solve_foot6d_rigid,
    batched_solve_woodbury_16,
    build_realistic_g1_batch_tensors,
)


class TestM38(unittest.TestCase):
    def test_part_b_analytical_order_theory_vs_impl_and_stiff_counterexample(self) -> None:
        res = run_pure_damping_analytical_tests()
        orders = res["observed_orders_finest_pair"]
        self.assertGreater(orders["EX"], 0.9)
        self.assertLess(orders["EX"], 1.15)
        self.assertGreater(orders["WB"], 0.9)
        self.assertLess(orders["WB"], 1.15)
        self.assertGreater(orders["CN_theta05"], 1.9)
        self.assertLess(orders["CN_theta05"], 2.15)
        # Actual implemented WB_CN_BE (CN+BE without BDF2 history) is 1st-order; theoretical TR-BDF2 is 2nd-order
        self.assertGreater(orders["WB_CN_BE_impl"], 0.9)
        self.assertLess(orders["WB_CN_BE_impl"], 1.15)
        self.assertGreater(orders["TRBDF2_theory"], 1.9)
        self.assertLess(orders["TRBDF2_theory"], 2.15)

        stiff = res["stiff_counterexample"]
        self.assertTrue(stiff["blowup_detected"]["EX"])
        self.assertTrue(stiff["sign_flip_detected"]["CN_theta05"])
        self.assertFalse(stiff["sign_flip_detected"]["WB"])
        self.assertLess(abs(stiff["amplification_R"]["WB_CN_BE_impl"]), 0.1)
        self.assertLess(abs(stiff["amplification_R"]["TRBDF2_theory"]), 0.2)

    def test_part_b_theta_solver_reduces_to_wb_at_theta_1(self) -> None:
        rng = np.random.default_rng(42)
        nv, m = 10, 4
        G = rng.normal(size=(nv, nv))
        M = G.T @ G + 2.0 * np.eye(nv)
        A_pd = 0.05 * np.eye(nv)
        J = rng.normal(size=(m, nv))
        c = np.array([100.0, 0.0, 250.0, 50.0])
        v = rng.normal(size=nv)
        v_free = rng.normal(size=nv)
        h = 0.002

        v1_t1, fv_t1, res_t1 = solve_theta_viscous_step(M, v, h, J, c, v_free, A_pd, theta=1.0)
        v1_d, _ = solve_direct_43(M + A_pd, J, c, h, v_free)
        self.assertLess(float(np.max(np.abs(v1_t1 - v1_d))), 1e-12)
        self.assertLess(res_t1, 1e-13)
        self.assertLess(float(np.max(np.abs(fv_t1 - (-c * (J @ v1_d))))), 1e-11)

        v1_cn, fv_cn, res_cn = solve_theta_viscous_step(M, v, h, J, c, v_free, A_pd, theta=0.5)
        self.assertLess(res_cn, 1e-13)
        self.assertLess(float(np.max(np.abs(fv_cn - (-0.5 * c * (J @ (v + v1_cn)))))), 1e-11)

    def test_part_b_variable_dt_history_alignment_and_clock(self) -> None:
        """Regression: verify dt_hist[k] == dt_s[k-1] for k>=1, exact MuJoCo clock, and exact total duration."""
        for method in ("WB_CN_BE", "WB_ADAPT"):
            s, tr, extra = run_m38_b_candidate(
                "B_static_dual", method, 2.5, 0.08, "default_pd",
                init_state_fn=lambda m, d, mt: _init_default_standing(m, d, mt, pitch_rad=0.0),
            )
            self.assertTrue(s.is_valid())
            t_arr = tr["t_start_s"]
            dt_arr = tr["dt_s"]
            dt_hist = tr["dt_hist_s"]
            self.assertAlmostEqual(float(np.sum(dt_arr)), 0.08, places=12)
            self.assertLess(extra["max_mj_time_err_s"], 1e-12)
            self.assertLess(extra["max_ctrl_boundary_err_s"], 1e-12)
            # For every k >= 1, mud history interval dt_hist[k] MUST equal previous physical step dt_s[k-1]
            self.assertLess(float(np.max(np.abs(dt_hist[1:] - dt_arr[:-1]))), 1e-15)
            # Timestamps must match cumulative sum of dt_s
            self.assertLess(float(np.max(np.abs(np.diff(t_arr) - dt_arr[:-1]))), 1e-15)

    def test_part_b_wb_variant_nonconvergence_blocks_pass(self) -> None:
        """Regression: ANY WB* variant (WB_ADAPT, WB_CN, WB_CN_BE) with pc_nonconverged_steps > 0 MUST FAIL."""
        dummy_run = M37RunSummary(
            case_id="F_closed_loop", method="WB_ADAPT", dt_ms=2.5, dt_s=2.5e-3, duration_s=0.40,
            n_substeps_target=557, n_substeps_completed=557, is_finite=True, diverged=False,
            terminated_early=False, term_reason="none", pc_nonconverged_steps=23,
        )
        dummy_gate = [
            {
                "case_id": "F_closed_loop", "method": "WB_ADAPT", "dt_ms": 2.5,
                "numeric_verdict": "PASS", "event_status": "NOT_APPLICABLE",
                "iteration_status": "NOT_APPLICABLE", "overall_verdict": "PASS",
                "recommended_pass": True, "status_reason": None,
            }
        ]
        enforced = enforce_wb_variant_iteration_gate(dummy_gate, [dummy_run])
        self.assertEqual(enforced[0]["iteration_status"], "FAIL")
        self.assertEqual(enforced[0]["overall_verdict"], "FAIL")
        self.assertFalse(enforced[0]["recommended_pass"])
        self.assertIn("pc_nonconverged_steps=23", enforced[0]["status_reason"])

    def test_part_b_var_dt_g_phase_impulse_exactness(self) -> None:
        """Regression: verify variable-dt G phase integration uses per-step dt_s, not median dt."""
        # Construct a synthetic variable-dt trace with 2 steps of 0.05s (F=100N) and 10 steps of 0.01s (F=200N)
        dt_arr = np.array([0.05, 0.05] + [0.01] * 10, dtype=np.float64)
        t_arr = np.concatenate([[0.0], np.cumsum(dt_arr[:-1])])
        F_arr = np.array([100.0, 100.0] + [200.0] * 10, dtype=np.float64)
        tr = {
            "t_start_s": t_arr,
            "dt_s": dt_arr,
            "F_mud_z_total_N": F_arr,
            "foot_max_sinkage_m": np.full((len(dt_arr), 2), 0.01),
            "root_pos_w": np.tile(np.array([0.0, 0.0, 0.7]), (len(dt_arr), 1)),
        }
        gw = analyze_exp_g_phases_var_dt(tr)
        # Exact impulse = 2*0.05*100 + 10*0.01*200 = 10 + 20 = 30.0 N*s (median dt=0.01 would give wrong 22.0!)
        self.assertAlmostEqual(gw["phase1_landing_0_0p25s"]["net_impulse_Ns"], 30.0, places=12)

    def test_part_c_exact_factorization_and_solvers_across_ranks(self) -> None:
        meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
        model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
        data = mujoco.MjData(model)
        _init_default_standing(model, data, meta, pitch_rad=0.12)
        lin = extract_g1_linearization(model, data, mud_surface_z=0.0)
        E_2, J_6 = extract_foot6d_factors(model, data, lin.left_bid, lin.right_bid, lin.patch_pos_w, lin.foot_com_pos_w)

        J_recon = np.vstack([E_2[0] @ J_6[:3, :], E_2[1] @ J_6[3:, :]])
        self.assertLess(float(np.max(np.abs(J_recon - lin.J_z))), 1e-13)

        kd_dof = _build_implicitfast_damping_diag(model)
        h = 0.625e-3
        A0 = 0.5 * ((lin.M + h * np.diag(kd_dof)) + (lin.M + h * np.diag(kd_dof)).T)
        rng = np.random.default_rng(7)
        v_free = rng.normal(size=model.nv)
        c_full = lin.c_patch_full

        masks = [
            (np.zeros(16), 0),
            (np.array([c_full] + [0.0] * 15), 1),
            (np.array([c_full] * 8 + [0.0] * 8), 3),
            (np.full(16, c_full), 6),
        ]
        for c_vec, expected_rank in masks:
            v_d, _ = solve_direct_43(A0, lin.J_z, c_vec, h, v_free)
            v_w, _ = solve_woodbury_16(A0, lin.J_z, c_vec, h, v_free)
            v_f, rf, _ = solve_foot6d_rigid(A0, E_2, J_6, c_vec, h, v_free)
            v_s, rs, _ = solve_algebraic_svd_6d(A0, lin.J_z, c_vec, h, v_free)
            self.assertEqual(rf, expected_rank)
            self.assertEqual(rs, expected_rank)
            self.assertLess(float(np.max(np.abs(v_w - v_d))), 1e-11)
            self.assertLess(float(np.max(np.abs(v_f - v_d))), 1e-11)
            self.assertLess(float(np.max(np.abs(v_s - v_d))), 1e-11)

    def test_part_e_batched_solvers_accuracy_isolation_reset_and_permutation(self) -> None:
        batch = build_realistic_g1_batch_tensors(12, seed=123, dtype=torch.float64, device="cpu")
        A0, Jz, E2, J6, c, vf, h = (
            batch["A0"], batch["J_z"], batch["E_2"], batch["J_6"], batch["c"], batch["v_free"], batch["h"]
        )
        o_d = batched_solve_direct_43(A0, Jz, c, h, vf)
        o_w = batched_solve_woodbury_16(A0, Jz, c, h, vf)
        o_f = batched_solve_foot6d_rigid(A0, E2, J6, c, h, vf, J_z_opt=Jz)

        self.assertTrue(bool(o_d.valid_mask.all()))
        self.assertTrue(bool(o_w.valid_mask.all()))
        self.assertTrue(bool(o_f.valid_mask.all()))
        self.assertLess(float(torch.max(torch.abs(o_w.v1 - o_d.v1))), 1e-11)
        self.assertLess(float(torch.max(torch.abs(o_f.v1 - o_d.v1))), 1e-11)
        self.assertLess(float(torch.max(o_f.norm_lin_res)), 1e-12)

        A0_bad = A0.clone()
        A0_bad[3] = -torch.eye(43, dtype=torch.float64)
        vf_bad = vf.clone()
        vf_bad[7, 0] = float("nan")
        for fn in (
            lambda: batched_solve_direct_43(A0_bad, Jz, c, h, vf_bad),
            lambda: batched_solve_woodbury_16(A0_bad, Jz, c, h, vf_bad),
            lambda: batched_solve_foot6d_rigid(A0_bad, E2, J6, c, h, vf_bad),
        ):
            ob = fn()
            self.assertFalse(bool(ob.valid_mask[3]))
            self.assertFalse(bool(ob.valid_mask[7]))
            healthy = torch.tensor([i for i in range(12) if i not in (3, 7)])
            self.assertTrue(bool(ob.valid_mask[healthy].all()))
            self.assertLess(float(torch.max(torch.abs(ob.v1[healthy] - o_d.v1[healthy]))), 1e-11)

        state = BatchedMudSolverState(12, nv=43, device="cpu", dtype=torch.float64)
        perm = torch.tensor([11, 2, 5, 0], dtype=torch.int64)
        state.step_subset(perm, A0[perm], E2[perm], J6[perm], c[perm], h, vf[perm])
        self.assertLess(float(torch.max(torch.abs(state.last_v1[perm] - o_d.v1[perm]))), 1e-11)
        self.assertEqual(int(state.step_count[1]), 0)
        self.assertEqual(int(state.step_count[11]), 1)
        state.reset_envs(torch.tensor([11, 5]))
        self.assertEqual(int(state.step_count[11]), 0)
        self.assertEqual(float(torch.max(torch.abs(state.last_v1[11]))), 0.0)
        self.assertEqual(int(state.step_count[2]), 1)


if __name__ == "__main__":
    unittest.main()
