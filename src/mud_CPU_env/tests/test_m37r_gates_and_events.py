"""M3.7-R negative gate tests (R1) & cycle/event state-machine unit tests (R2)."""

from __future__ import annotations

import unittest
import numpy as np

from mud_CPU_env.m37_coupling import M37RunSummary
from mud_CPU_env.m37_gates import (
    VERDICT_FAIL,
    VERDICT_INSUFFICIENT,
    VERDICT_PASS,
    check_ex_ref_reliability,
    compare_two_m37_runs,
    evaluate_m37_method_sweep,
)
from mud_CPU_env.m37r_events import extract_mud_cycle_events


def _make_summary(
    case_id: str = "T_case",
    method: str = "WB",
    dt_ms: float = 0.625,
    duration_s: float = 0.40,
    max_sinkage_mm: float = 20.0,
    peak_force_N: float = 500.0,
    net_impulse_Ns: float = 120.0,
    final_pelvis_z_m: float = 0.68,
    is_finite: bool = True,
    diverged: bool = False,
    terminated_early: bool = False,
    pc_nonconverged_steps: int = 0,
    n_substeps_completed: int | None = None,
) -> M37RunSummary:
    dt_s = dt_ms * 1e-3
    target = int(round(duration_s / dt_s))
    comp = target if n_substeps_completed is None else n_substeps_completed
    return M37RunSummary(
        case_id=case_id,
        method=method,
        dt_ms=dt_ms,
        dt_s=dt_s,
        duration_s=duration_s,
        n_substeps_target=target,
        n_substeps_completed=comp,
        is_finite=is_finite,
        diverged=diverged,
        terminated_early=terminated_early,
        term_reason="early" if terminated_early else "none",
        anomaly_flags=[],
        max_ncon=0,
        mj_warning_count=0,
        wall_time_s=0.1,
        mean_step_us=100.0,
        first_contact_ms=60.0,
        first_20ms_max_mud_force_N=0.0,
        max_sinkage_mm=max_sinkage_mm,
        peak_force_N=peak_force_N,
        min_force_N=0.0,
        net_impulse_Ns=net_impulse_Ns,
        pos_impulse_Ns=net_impulse_Ns,
        neg_impulse_Ns=0.0,
        final_pelvis_z_m=final_pelvis_z_m,
        last_0p2s_F_std_N=5.0,
        max_abs_foot_pitch_deg=5.0,
        max_abs_foot_roll_deg=2.0,
        max_abs_foot_angvel_rad_s=1.0,
        max_abs_foot_torque_Nm=10.0,
        end_left_depth_mm=10.0,
        end_right_depth_mm=10.0,
        v_pred_err_rms=1e-6,
        v_pred_err_p95=1e-6,
        v_pred_err_max=1e-6,
        v_pred_worst_step=0,
        patch_vel_err_rms_mps=1e-6,
        patch_vel_err_max_mps=1e-6,
        visc_force_mismatch_rms_N=1e-5,
        visc_force_mismatch_p95_N=1e-5,
        visc_force_mismatch_max_N=1e-5,
        visc_force_worst_step=0,
        max_linear_res_norm=1e-16,
        max_decomp_err_N=1e-14,
        pc_nonconverged_steps=pc_nonconverged_steps,
        max_airborne_residual_force_N=0.0,
    )


class TestM37RGatesNegative(unittest.TestCase):
    def test_unreliable_or_missing_ex_ref_never_passes(self) -> None:
        """Codex R1 counterexample: identical runs with ex_ref_reliable=False MUST NOT pass."""
        runs = [_make_summary(dt_ms=dt) for dt in (2.5, 1.25, 0.625)]
        ex_ref = _make_summary(method="EX", dt_ms=0.625)

        res_unrel = evaluate_m37_method_sweep(runs, ex_finest_ref=ex_ref, ex_ref_reliable=False)
        self.assertFalse(res_unrel[0]["pass_all_4gates"])
        self.assertEqual(res_unrel[0]["numeric_verdict"], VERDICT_INSUFFICIENT)
        self.assertEqual(res_unrel[0]["overall_verdict"], VERDICT_INSUFFICIENT)
        self.assertFalse(res_unrel[0]["recommended_pass"])

        res_none = evaluate_m37_method_sweep(runs, ex_finest_ref=None, ex_ref_reliable=True)
        self.assertFalse(res_none[0]["pass_all_4gates"])
        self.assertEqual(res_none[0]["numeric_verdict"], VERDICT_INSUFFICIENT)

    def test_bad_halving_ratio_is_insufficient(self) -> None:
        runs = [_make_summary(dt_ms=dt) for dt in (5.0, 1.25, 0.625)]
        ex_ref = _make_summary(method="EX", dt_ms=0.625)
        res = evaluate_m37_method_sweep(runs, ex_finest_ref=ex_ref, ex_ref_reliable=True)
        self.assertFalse(res[0]["pass_all_4gates"])
        self.assertEqual(res[0]["numeric_verdict"], VERDICT_INSUFFICIENT)

    def test_ex_ref_reliability_requires_adjacent_halving_and_same_window(self) -> None:
        # Non-halving ratio (0.625 vs 0.15625) -> unreliable!
        ex_runs_bad_ratio = [_make_summary(method="EX", dt_ms=0.625), _make_summary(method="EX", dt_ms=0.15625)]
        ref, rel, info = check_ex_ref_reliability(ex_runs_bad_ratio)
        self.assertIsNone(ref)
        self.assertFalse(rel)
        self.assertIn("not_adjacent_halving", info["reason"])

        # Mismatched duration -> unreliable!
        ex_runs_bad_dur = [
            _make_summary(method="EX", dt_ms=0.3125, duration_s=0.40),
            _make_summary(method="EX", dt_ms=0.15625, duration_s=0.80),
        ]
        ref2, rel2, _ = check_ex_ref_reliability(ex_runs_bad_dur)
        self.assertIsNone(ref2)
        self.assertFalse(rel2)

    def test_near_zero_impulse_never_auto_passes(self) -> None:
        a = _make_summary(dt_ms=1.25, net_impulse_Ns=0.1)
        b = _make_summary(dt_ms=0.625, net_impulse_Ns=0.1)
        cmp_res = compare_two_m37_runs(a, b)
        self.assertFalse(cmp_res["pass_4gates"])
        self.assertEqual(cmp_res["verdict"], VERDICT_INSUFFICIENT)

    def test_early_termination_iteration_nonconv_and_event_fail(self) -> None:
        runs = [
            _make_summary(dt_ms=2.5, pc_nonconverged_steps=5),
            _make_summary(dt_ms=1.25),
            _make_summary(dt_ms=0.625),
        ]
        ex_ref = _make_summary(method="EX", dt_ms=0.625)
        res = evaluate_m37_method_sweep(
            runs,
            ex_finest_ref=ex_ref,
            ex_ref_reliable=True,
            event_checks_by_dt={2.5: {"passed": False, "reason": "no_reentry"}},
        )
        # Numeric 4-gates pass, but iteration & event FAIL -> overall FAIL, not recommended
        self.assertTrue(res[0]["pass_all_4gates"])
        self.assertEqual(res[0]["iteration_status"], VERDICT_FAIL)
        self.assertEqual(res[0]["event_status"], VERDICT_FAIL)
        self.assertEqual(res[0]["overall_verdict"], VERDICT_FAIL)
        self.assertFalse(res[0]["recommended_pass"])

        # Early termination -> candidate invalid -> FAIL
        runs_early = [_make_summary(dt_ms=2.5, terminated_early=True), _make_summary(dt_ms=1.25), _make_summary(dt_ms=0.625)]
        res_e = evaluate_m37_method_sweep(runs_early, ex_finest_ref=ex_ref, ex_ref_reliable=True)
        self.assertFalse(res_e[0]["pass_all_4gates"])
        self.assertEqual(res_e[0]["overall_verdict"], VERDICT_FAIL)

    def test_valid_sweep_passes_cleanly(self) -> None:
        runs = [_make_summary(dt_ms=dt) for dt in (2.5, 1.25, 0.625)]
        ex_ref = _make_summary(method="EX", dt_ms=0.625)
        res = evaluate_m37_method_sweep(runs, ex_finest_ref=ex_ref, ex_ref_reliable=True)
        self.assertTrue(res[0]["pass_all_4gates"])
        self.assertEqual(res[0]["overall_verdict"], VERDICT_PASS)
        self.assertTrue(res[0]["recommended_pass"])


class TestM37REventStateMachine(unittest.TestCase):
    def test_fall_excludes_subsequent_cycles_and_jitter_not_double_counted(self) -> None:
        dt_s = 0.001
        n = 2000  # 2.0 s
        t = np.arange(n) * dt_s
        sink = np.zeros((n, 2), dtype=np.float64)
        F = np.zeros(n, dtype=np.float64)
        pelvis = np.full((n, 3), [0.0, 0.0, 0.70], dtype=np.float64)
        q = np.zeros(n, dtype=np.float64)
        zmax = np.zeros(n, dtype=np.float64)

        # Cycle 1: entry 0.05..0.30 (with 1-ms jitter at 0.15), pullout 0.25..0.30, airborne 0.30..0.50, reentry 0.50..0.80
        sink[50:300, :] = 0.02
        F[50:250] = 300.0
        F[250:300] = -100.0
        q[50:300] = 1000.0
        zmax[50:300] = 0.02
        # 1 ms jitter at i=150 (must NOT count as airborne)
        sink[150, :] = 0.0
        F[150] = 0.0

        # Reentry at 0.50..0.80
        sink[500:800, :] = 0.02
        F[500:750] = 300.0
        F[750:800] = -100.0

        # Fall at 1.00 s! Any cycle after 1.00 s must be ignored
        pelvis[1000:, 2] = 0.20
        sink[1200:1500, :] = 0.02
        F[1200:1500] = 300.0

        ev = extract_mud_cycle_events(
            {"t_start_s": t, "F_mud_z_total_N": F, "foot_max_sinkage_m": sink, "root_pos_w": pelvis, "max_q_thix": q, "max_z_max": zmax},
            dt_s=dt_s,
            fall_pelvis_z_m=0.35,
        )
        self.assertTrue(ev["fall_detected"])
        self.assertAlmostEqual(ev["fall_time_s"], 1.0, places=4)
        self.assertEqual(ev["valid_complete_cycles"], 1)
        self.assertTrue(ev["all_airborne_zero_force"])
        self.assertTrue(ev["all_history_released"])
        self.assertTrue(ev["last_reentry_load_recovered"])


if __name__ == "__main__":
    unittest.main()
