"""Unit tests for M3.5 Phase 1 CPU experiments (A, B, C, E).

Uses Python standard library `unittest` so it runs cleanly in `motion-rl` without
extra dependencies (and is also pytest-compatible). Tests physical invariants,
constitutive parity with frozen Mud Model V1.0, gate integrity (strict halving,
non-finite/blowup rejection, near-zero impulse handling), explicit viscous
instability detection without masking, and coupled semi-implicit stability —
without hardcoding experiment outcome numbers.
"""

from __future__ import annotations

import json
import math
import unittest

import numpy as np
import torch

from mud_GPU_env.batched_foot import BatchedDualFootMudModel
from mud_GPU_env.params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL, UnresolvedAssumptions
from mud_CPU_env.exp_a_prescribed import (
    analytic_motion_a,
    patch_depths_and_vels,
    run_exp_a_single,
    sole_patch_offsets_center,
)
from mud_CPU_env.exp_b_1dof import EXP_B_G1_MASS, EXP_B_SMALL_MASS_STRESS, run_exp_b_single
from mud_CPU_env.exp_c_3dof import (
    EXP_C_ECCENTRIC_MIRROR,
    EXP_C_ECCENTRIC_POS,
    EXP_C_FLAT_DEGENERACY,
    run_exp_c_single,
)
from mud_CPU_env.metrics import (
    RunMetrics,
    evaluate_dt_sweep,
    piecewise_linear_negative_integral,
    trapz_integral,
)


class TestM35ABCE(unittest.TestCase):
    def test_sole_patch_offsets_symmetry_and_area(self) -> None:
        sole = G1SoleGeometry()
        dxs, dys, dA = sole_patch_offsets_center(sole)
        self.assertEqual(len(dxs), 8)
        self.assertEqual(len(dys), 8)
        self.assertTrue(math.isclose(8.0 * dA, sole.flat_area, rel_tol=1e-12, abs_tol=1e-15))
        self.assertLess(abs(float(np.mean(dxs))), 1e-15)
        self.assertLess(abs(float(np.mean(dys))), 1e-15)
        pts = set((round(float(x), 12), round(float(y), 12)) for x, y in zip(dxs, dys))
        neg_pts = set((round(float(-x), 12), round(float(-y), 12)) for x, y in zip(dxs, dys))
        self.assertEqual(pts, neg_pts)

    def test_patch_jacobian_finite_difference_and_signs(self) -> None:
        dxs, dys, _ = sole_patch_offsets_center()
        zc, th, ph = 0.02, 0.12, -0.07
        _, _, dd_dth, dd_dph = patch_depths_and_vels(zc, 0.0, th, 0.0, ph, 0.0, dxs, dys)
        eps = 1e-7
        d_th_p, _, _, _ = patch_depths_and_vels(zc, 0.0, th + eps, 0.0, ph, 0.0, dxs, dys)
        d_th_m, _, _, _ = patch_depths_and_vels(zc, 0.0, th - eps, 0.0, ph, 0.0, dxs, dys)
        d_ph_p, _, _, _ = patch_depths_and_vels(zc, 0.0, th, 0.0, ph + eps, 0.0, dxs, dys)
        d_ph_m, _, _, _ = patch_depths_and_vels(zc, 0.0, th, 0.0, ph - eps, 0.0, dxs, dys)

        np.testing.assert_allclose(dd_dth, (d_th_p - d_th_m) / (2.0 * eps), rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(dd_dph, (d_ph_p - d_ph_m) / (2.0 * eps), rtol=1e-7, atol=1e-9)
        self.assertTrue(bool(np.all(dd_dth[dxs > 0] > 0)))
        self.assertTrue(bool(np.all(dd_dph[dys < 0] > 0)))

    def test_exp_a_parity_with_batched_dual_foot_raw_d4a(self) -> None:
        dt_ms = 2.5
        dt_s = dt_ms * 1e-3
        m_a, tr_a = run_exp_a_single(dt_ms=dt_ms, motion="flat", duration_s=0.40)
        self.assertTrue(m_a.is_valid())

        sole = G1SoleGeometry()
        cfg = BatchedMudFootConfig(
            params=TABLE_S1_VERTICAL[25],
            assumptions=UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02),
            use_viscous_implicit_06kg=False,
            tangential_control_enabled=False,
            suction_enabled=True,
        )
        model = BatchedDualFootMudModel(1, cfg, sole=sole, device="cpu", dtype=torch.float64)
        ts = tr_a["t_s"]
        F_batched = np.zeros_like(ts)
        q = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=torch.float64)
        ang = torch.zeros((1, 2, 3), dtype=torch.float64)

        for k in range(1, len(ts)):
            zc1, zd1, _, _ = analytic_motion_a(float(ts[k]), 0.40, 0.0)
            pos = torch.zeros((1, 2, 3), dtype=torch.float64)
            pos[..., 2] = -sole.z_sole - zc1
            lin = torch.zeros((1, 2, 3), dtype=torch.float64)
            lin[..., 2] = -zd1
            out = model.step(pos, q, lin, ang, dt_s)
            F_batched[k] = float(out.F_mud_z[0, 0].item())

        self.assertLess(abs(float(np.max(F_batched)) - m_a.peak_force_N) / max(m_a.peak_force_N, 1.0), 5e-3)
        self.assertLess(
            abs(trapz_integral(ts, F_batched) - m_a.net_impulse_Ns) / max(abs(m_a.net_impulse_Ns), 1.0), 5e-3
        )

    def test_exp_c_flat_degeneracy_matches_exp_b_g1_mass(self) -> None:
        for integrator in ("explicit_viscous", "semi_implicit_viscous"):
            with self.subTest(integrator=integrator):
                dt_ms = 1.25
                mb, tb = run_exp_b_single(dt_ms=dt_ms, cfg=EXP_B_G1_MASS, integrator=integrator)
                mc, tc = run_exp_c_single(dt_ms=dt_ms, cfg=EXP_C_FLAT_DEGENERACY, integrator=integrator)
                self.assertTrue(mb.is_valid() and mc.is_valid())
                np.testing.assert_allclose(tc["z_c_m"], tb["z_m"], rtol=0.0, atol=1e-12)
                np.testing.assert_allclose(tc["F_mud_z_step_applied_N"], tb["F_mud_z_step_applied_N"], rtol=0.0, atol=1e-10)
                np.testing.assert_allclose(tc["F_mud_z_node_N"], tb["F_mud_z_node_N"], rtol=0.0, atol=1e-10)
                self.assertLess(float(np.max(np.abs(tc["theta_rad"]))), 1e-14)
                self.assertLess(float(np.max(np.abs(tc["phi_rad"]))), 1e-14)

    def test_exp_c_mirror_symmetry_exact(self) -> None:
        for integrator in ("explicit_viscous", "semi_implicit_viscous"):
            with self.subTest(integrator=integrator):
                dt_ms = 0.625
                mp, tp = run_exp_c_single(dt_ms=dt_ms, cfg=EXP_C_ECCENTRIC_POS, integrator=integrator)
                mm, tm = run_exp_c_single(dt_ms=dt_ms, cfg=EXP_C_ECCENTRIC_MIRROR, integrator=integrator)
                self.assertTrue(mp.is_valid() and mm.is_valid())
                np.testing.assert_allclose(tp["z_c_m"], tm["z_c_m"], rtol=0.0, atol=1e-12)
                np.testing.assert_allclose(tp["z_deep_m"], tm["z_deep_m"], rtol=0.0, atol=1e-12)
                np.testing.assert_allclose(tp["F_mud_z_step_applied_N"], tm["F_mud_z_step_applied_N"], rtol=0.0, atol=1e-10)
                np.testing.assert_allclose(tp["theta_rad"], -tm["theta_rad"], rtol=0.0, atol=1e-12)
                np.testing.assert_allclose(tp["phi_rad"], -tm["phi_rad"], rtol=0.0, atol=1e-12)
                np.testing.assert_allclose(tp["tau_pitch_step_applied_Nm"], -tm["tau_pitch_step_applied_Nm"], rtol=0.0, atol=1e-10)
                np.testing.assert_allclose(tp["tau_roll_step_applied_Nm"], -tm["tau_roll_step_applied_Nm"], rtol=0.0, atol=1e-10)

    def test_discrete_momentum_closure_b_and_c(self) -> None:
        """Verify step-applied force/torque closes discrete linear & angular momentum to machine precision."""
        for integrator in ("explicit_viscous", "semi_implicit_viscous"):
            with self.subTest(bench="B", integrator=integrator):
                mb, tb = run_exp_b_single(dt_ms=2.5, cfg=EXP_B_G1_MASS, integrator=integrator)
                self.assertTrue(mb.is_valid())
                self.assertEqual(len(tb["F_mud_z_step_applied_N"]), mb.n_steps)
                self.assertEqual(len(tb["F_mud_z_node_N"]), mb.n_steps + 1)
                self.assertLess(mb.max_step_lin_mom_err_Ns, 1e-11)
                self.assertLess(mb.cum_lin_mom_err_Ns, 1e-10)
                self.assertAlmostEqual(
                    mb.net_impulse_Ns,
                    float(np.sum(tb["F_mud_z_step_applied_N"]) * mb.dt_s),
                    places=12,
                )
            with self.subTest(bench="C", integrator=integrator):
                mc, tc = run_exp_c_single(dt_ms=1.25, cfg=EXP_C_ECCENTRIC_POS, integrator=integrator)
                self.assertTrue(mc.is_valid())
                self.assertEqual(len(tc["F_mud_z_step_applied_N"]), mc.n_steps)
                self.assertEqual(len(tc["F_mud_z_node_N"]), mc.n_steps + 1)
                self.assertLess(mc.max_step_lin_mom_err_Ns, 1e-11)
                self.assertLess(mc.cum_lin_mom_err_Ns, 1e-10)
                self.assertLess(mc.max_step_pitch_ang_mom_err_Nms, 1e-11)
                self.assertLess(mc.cum_pitch_ang_mom_err_Nms, 1e-10)
                self.assertLess(mc.max_step_roll_ang_mom_err_Nms, 1e-11)
                self.assertLess(mc.cum_roll_ang_mom_err_Nms, 1e-10)

    def test_strict_json_serialization_for_diverged_run(self) -> None:
        m_exp, _ = run_exp_b_single(dt_ms=5.0, cfg=EXP_B_SMALL_MASS_STRESS, integrator="explicit_viscous")
        d = m_exp.to_dict()
        raw = json.dumps(d, allow_nan=False)
        parsed = json.loads(raw)
        self.assertTrue(parsed["diverged"])
        self.assertFalse(parsed["is_finite"])
        self.assertIsNone(parsed["max_sinkage_mm"])
        self.assertGreater(len(parsed["anomaly_flags"]), 0)

    def test_small_mass_explicit_blowup_not_masked_and_semi_implicit_stable(self) -> None:
        m_exp, _ = run_exp_b_single(dt_ms=5.0, cfg=EXP_B_SMALL_MASS_STRESS, integrator="explicit_viscous")
        m_imp, _ = run_exp_b_single(dt_ms=5.0, cfg=EXP_B_SMALL_MASS_STRESS, integrator="semi_implicit_viscous")
        self.assertGreater(m_exp.max_hc_over_m, 2.0)
        self.assertFalse(m_exp.is_valid())
        self.assertTrue(m_exp.diverged)
        self.assertGreater(len(m_exp.anomaly_flags), 0)
        self.assertTrue(m_imp.is_valid())
        self.assertGreater(m_imp.max_sinkage_mm, 0.0)

    def test_gate_rejects_skipped_dt_level_and_invalid_reference(self) -> None:
        def _dummy_metric(
            dt_ms: float, valid: bool = True, net_imp: float = 50.0, abs_imp: float = 55.0
        ) -> RunMetrics:
            return RunMetrics(
                case_id="dummy",
                integrator="test",
                dt_ms=dt_ms,
                dt_s=dt_ms * 1e-3,
                duration_s=0.40,
                n_steps=int(round(0.40 / (dt_ms * 1e-3))),
                is_finite=valid,
                diverged=not valid,
                anomaly_flags=[] if valid else ["numerical_blowup"],
                max_sinkage_mm=20.0,
                peak_force_N=300.0,
                net_impulse_Ns=net_imp,
                neg_impulse_Ns=-2.5,
                total_abs_impulse_Ns=abs_imp,
            )

        skipped = evaluate_dt_sweep([_dummy_metric(5.0), _dummy_metric(1.25), _dummy_metric(0.625)])
        self.assertFalse(skipped[0].pass_both_refs)
        self.assertTrue(any("step_ratio_mismatch" in r for r in skipped[0].reject_reasons))

        bad_ref = evaluate_dt_sweep([_dummy_metric(5.0), _dummy_metric(2.5, valid=False), _dummy_metric(1.25)])
        self.assertFalse(bad_ref[0].pass_both_refs)
        self.assertTrue(any("ref_invalid" in r for r in bad_ref[0].reject_reasons))

        near_zero = evaluate_dt_sweep(
            [
                _dummy_metric(5.0, net_imp=0.20, abs_imp=40.0),
                _dummy_metric(2.5, net_imp=0.10, abs_imp=40.0),
                _dummy_metric(1.25, net_imp=0.05, abs_imp=40.0),
            ]
        )
        self.assertIsNotNone(near_zero[0].vs_half)
        assert near_zero[0].vs_half is not None
        self.assertTrue(near_zero[0].vs_half.net_impulse_near_zero)
        self.assertTrue(near_zero[0].pass_both_refs)

    def test_piecewise_linear_negative_integral_exact(self) -> None:
        t = np.array([0.0, 2.0])
        y = np.array([1.0, -1.0])
        self.assertTrue(math.isclose(piecewise_linear_negative_integral(t, y), -0.5, abs_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
