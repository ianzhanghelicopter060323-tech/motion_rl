"""M3.7-R complete supplementary experiment suite (R1 through R6).

Preserves all M3.7 r01 artifacts strictly read-only and writes all new outputs under
runs/g1_mud/m37r_5ae0f2/<round_dir>/.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch

from mud_CPU_env.exp_d_mujoco import (
    DEFAULT_CKPT_PATH,
    DEFAULT_META_PATH,
    StandaloneDualActor,
    _quat_wxyz_to_rotmat,
)
from mud_CPU_env.m37_coupling import M37RunSummary, M37SimConfig, M37_DT_MS_ALL, run_m37_simulation
from mud_CPU_env.m37_experiments import (
    _init_default_standing,
    _make_single_foot_eccentric_init,
    _make_single_foot_targets,
    _pelvis_pullout_reentry_wrench,
    _save_npz_trace,
)
from mud_CPU_env.m37_gates import (
    VERDICT_FAIL,
    VERDICT_INSUFFICIENT,
    VERDICT_PASS,
    check_ex_ref_reliability,
    compare_two_m37_runs,
    evaluate_m37_method_sweep,
)
from mud_CPU_env.m37r_events import (
    analyze_exp_c_windows,
    analyze_exp_g_phases,
    extract_mud_cycle_events,
)
from mud_CPU_env.m37r_r4_limits import run_r4_joint_limit_controlled_study
from mud_CPU_env.metrics import sanitize_json_value

REPO_ROOT = Path(__file__).resolve().parents[2]
OLD_R01_DIR = REPO_ROOT / "runs/g1_mud/m37_7e5062/r01"


# ---------------------------------------------------------------------------
# R1: Re-judge original 222 rows from M3.7 r01 with strict R1 m37_gates.py
# ---------------------------------------------------------------------------
def _summary_from_r01_csv_row(row: Dict[str, str]) -> M37RunSummary:
    def _f(k: str, default: float = 0.0) -> float:
        v = row.get(k, "")
        if v in ("", "None", "null"):
            return default
        return float(v)

    def _i(k: str, default: int = 0) -> int:
        v = row.get(k, "")
        if v in ("", "None", "null"):
            return default
        return int(float(v))

    def _b(k: str, default: bool = False) -> bool:
        v = row.get(k, "")
        return v == "True" if v != "" else default

    flags_raw = row.get("anomaly_flags", "")
    flags = [x for x in flags_raw.split(";") if x] if flags_raw not in ("", "[]", "None") else []
    return M37RunSummary(
        case_id=row["case_id"],
        method=row["method"],
        dt_ms=_f("dt_ms"),
        dt_s=_f("dt_s"),
        duration_s=_f("duration_s"),
        n_substeps_target=_i("n_substeps_target"),
        n_substeps_completed=_i("n_substeps_completed"),
        is_finite=_b("is_finite"),
        diverged=_b("diverged"),
        terminated_early=_b("terminated_early"),
        term_reason=row.get("term_reason", "none"),
        anomaly_flags=flags,
        max_ncon=_i("max_ncon"),
        mj_warning_count=_i("mj_warning_count"),
        wall_time_s=_f("wall_time_s"),
        mean_step_us=_f("mean_step_us"),
        first_contact_ms=None if row.get("first_contact_ms", "") in ("", "None") else _f("first_contact_ms"),
        first_20ms_max_mud_force_N=_f("first_20ms_max_mud_force_N"),
        max_sinkage_mm=_f("max_sinkage_mm", float("nan")),
        peak_force_N=_f("peak_force_N", float("nan")),
        min_force_N=_f("min_force_N", float("nan")),
        net_impulse_Ns=_f("net_impulse_Ns", float("nan")),
        pos_impulse_Ns=_f("pos_impulse_Ns", float("nan")),
        neg_impulse_Ns=_f("neg_impulse_Ns", float("nan")),
        final_pelvis_z_m=_f("final_pelvis_z_m", float("nan")),
        last_0p2s_F_std_N=_f("last_0p2s_F_std_N", float("nan")),
        max_abs_foot_pitch_deg=_f("max_abs_foot_pitch_deg", float("nan")),
        max_abs_foot_roll_deg=_f("max_abs_foot_roll_deg", float("nan")),
        max_abs_foot_angvel_rad_s=_f("max_abs_foot_angvel_rad_s", float("nan")),
        max_abs_foot_torque_Nm=_f("max_abs_foot_torque_Nm", float("nan")),
        end_left_depth_mm=_f("end_left_depth_mm", float("nan")),
        end_right_depth_mm=_f("end_right_depth_mm", float("nan")),
        v_pred_err_rms=_f("v_pred_err_rms"),
        v_pred_err_p95=_f("v_pred_err_p95"),
        v_pred_err_max=_f("v_pred_err_max"),
        v_pred_worst_step=_i("v_pred_worst_step", -1),
        patch_vel_err_rms_mps=_f("patch_vel_err_rms_mps"),
        patch_vel_err_max_mps=_f("patch_vel_err_max_mps"),
        visc_force_mismatch_rms_N=_f("visc_force_mismatch_rms_N"),
        visc_force_mismatch_p95_N=_f("visc_force_mismatch_p95_N"),
        visc_force_mismatch_max_N=_f("visc_force_mismatch_max_N"),
        visc_force_worst_step=_i("visc_force_worst_step", -1),
        max_linear_res_norm=_f("max_linear_res_norm"),
        max_decomp_err_N=_f("max_decomp_err_N"),
        pc_nonconverged_steps=_i("pc_nonconverged_steps"),
        had_full_airborne_after_contact=_b("had_full_airborne_after_contact"),
        had_reentry_after_airborne=_b("had_reentry_after_airborne"),
        max_airborne_residual_force_N=_f("max_airborne_residual_force_N"),
    )


def run_r1_rejudge_r01_222(out_dir: Path) -> Dict[str, Any]:
    """Re-judge all 222 rows of M3.7 r01 under strict R1 gate logic and output change list."""
    runs_csv = OLD_R01_DIR / "m37_all_runs.csv"
    old_gates_csv = OLD_R01_DIR / "m37_all_gates.csv"

    by_case_method: Dict[str, Dict[str, List[M37RunSummary]]] = {}
    with runs_csv.open("r", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            s = _summary_from_r01_csv_row(row)
            by_case_method.setdefault(s.case_id, {}).setdefault(s.method, []).append(s)

    old_gate_map: Dict[Tuple[str, str, float], Dict[str, str]] = {}
    with old_gates_csv.open("r", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            old_gate_map[(row["case_id"], row["method"], float(row["dt_ms"]))] = row

    rejudged_rows: List[Dict[str, Any]] = []
    diffs: List[Dict[str, Any]] = []
    ex_rel_summary: Dict[str, Any] = {}

    for case_id in sorted(by_case_method.keys()):
        m_dict = by_case_method[case_id]
        ex_ref, ex_rel, ex_info = check_ex_ref_reliability(m_dict.get("EX", []))
        ex_rel_summary[case_id] = ex_info
        for method in sorted(m_dict.keys()):
            ev_map = None
            if case_id == "G_pullout_reentry":
                ev_map = {
                    r.dt_ms: {
                        "passed": bool(r.had_full_airborne_after_contact and r.had_reentry_after_airborne),
                        "reason": None if (r.had_full_airborne_after_contact and r.had_reentry_after_airborne) else "no_airborne_or_no_reentry",
                    }
                    for r in m_dict[method]
                }
            new_gates = evaluate_m37_method_sweep(
                m_dict[method], ex_finest_ref=ex_ref, ex_ref_reliable=ex_rel, event_checks_by_dt=ev_map
            )
            for g in new_gates:
                old_row = old_gate_map[(case_id, method, float(g["dt_ms"]))]
                old_pass_all = old_row["pass_all_4gates"] == "True"
                new_pass_all = bool(g["pass_all_4gates"])
                rec = {
                    "case_id": case_id,
                    "method": method,
                    "dt_ms": g["dt_ms"],
                    "old_pass_all_4gates": old_pass_all,
                    "new_pass_all_4gates": new_pass_all,
                    "numeric_verdict": g["numeric_verdict"],
                    "event_status": g["event_status"],
                    "iteration_status": g["iteration_status"],
                    "overall_verdict": g["overall_verdict"],
                    "recommended_pass": g["recommended_pass"],
                    "status_reason": g["status_reason"] or "",
                }
                rejudged_rows.append(rec)
                # Track any row where pass_all changed OR where R1 adds INSUFFICIENT_EVIDENCE / event_fail / iter_fail
                if (
                    old_pass_all != new_pass_all
                    or g["numeric_verdict"] == VERDICT_INSUFFICIENT
                    or g["event_status"] == VERDICT_FAIL
                    or g["iteration_status"] == VERDICT_FAIL
                ):
                    diffs.append(rec)

    # Write CSV & JSON
    csv_path = out_dir / "r1_rejudge_222.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rejudged_rows[0].keys()))
        w.writeheader()
        w.writerows(rejudged_rows)

    res = sanitize_json_value(
        {
            "total_rows": len(rejudged_rows),
            "n_pass_all_changed": sum(1 for r in rejudged_rows if r["old_pass_all_4gates"] != r["new_pass_all_4gates"]),
            "n_insufficient_evidence": sum(1 for r in rejudged_rows if r["numeric_verdict"] == VERDICT_INSUFFICIENT),
            "n_event_fail": sum(1 for r in rejudged_rows if r["event_status"] == VERDICT_FAIL),
            "n_iter_fail": sum(1 for r in rejudged_rows if r["iteration_status"] == VERDICT_FAIL),
            "n_recommended_pass": sum(1 for r in rejudged_rows if r["recommended_pass"]),
            "ex_reliability_by_case": ex_rel_summary,
            "notable_changes_and_flags": diffs,
            "csv_path": str(csv_path),
        }
    )
    (out_dir / "r1_rejudge_diff.json").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# R2: Reconstruct H1 valid cycles (legacy regression, free attempt, guided rig)
# ---------------------------------------------------------------------------
def _vertical_cycle_900(t: float, period_s: float = 0.80) -> np.ndarray:
    """Smooth periodic vertical pelvis force [N]: push -150 N, pullout +900 N, reentry -200 N."""
    tau = t % period_s
    if tau < 0.25:
        fz = -150.0 * (math.sin(math.pi * tau / 0.25) ** 2)
    elif tau < 0.55:
        fz = +900.0 * (math.sin(math.pi * (tau - 0.25) / 0.30) ** 2)
    else:
        fz = -200.0 * (math.sin(math.pi * (tau - 0.55) / 0.25) ** 2)
    return np.array([0.0, 0.0, fz, 0.0, 0.0, 0.0], dtype=np.float64)


def _guided_rig_wrench(t: float, _model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Explicitly labeled assisted vertical-guide testbench wrench (ALL 6 components logged per step).

    - Vertical load: identical smooth 0.80 s push/pull/reentry cycle (-150 / +900 / -200 N).
    - Planar xy guide: F_xy = -400*(xy - 0) - 40*v_xy [N]
    - Attitude upright guide: tau_rpy = -200*rot_err - 20*omega_world [N*m]
    (Gentle gains chosen so explicit xfrc_applied guide is stable up to dt = 5.0 ms.)
    Does NOT alter mud parameters, add hard bottom, reset mud history, or overwrite state.
    """
    w = _vertical_cycle_900(t, 0.80)
    x, y = float(data.qpos[0]), float(data.qpos[1])
    vx, vy = float(data.qvel[0]), float(data.qvel[1])
    w[0] = -400.0 * x - 40.0 * vx
    w[1] = -400.0 * y - 40.0 * vy
    R = _quat_wxyz_to_rotmat(data.qpos[3:7])
    ex = 0.5 * (R[2, 1] - R[1, 2])
    ey = 0.5 * (R[0, 2] - R[2, 0])
    ez = 0.5 * (R[1, 0] - R[0, 1])
    w_world = R @ data.qvel[3:6]
    w[3:6] = -200.0 * np.array([ex, ey, ez]) - 20.0 * w_world
    return w


def run_r2_h1_cycles(out_dir: Path, quick: bool = False) -> Dict[str, Any]:
    """Run R2: H1 legacy failure regression + free whole-body attempt + guided-rig 10 valid cycles."""
    # 1. Legacy H1 regression (exact original +650 N free whole-body, WB 0.625 ms, 8.0 s)
    s_leg, tr_leg = run_m37_simulation(
        M37SimConfig("H1_legacy_failed", "WB", 0.625, 8.0, "default_pd"),
        init_state_fn=lambda m, d, mt: _init_default_standing(m, d, mt, pitch_rad=0.0),
        external_pelvis_wrench_fn=lambda t: _pelvis_pullout_reentry_wrench(t, 0.80),
        record_full_traces=True,
    )
    _save_npz_trace(out_dir, "H1_legacy_failed", "WB", 0.625, tr_leg)
    ev_leg = extract_mud_cycle_events(tr_leg, dt_s=s_leg.dt_s, fall_pelvis_z_m=0.35)
    legacy_rec = {"summary": s_leg.to_dict(), "events": ev_leg}

    # 2. Free whole-body attempt with +900 N vertical pull (no xy/attitude guide)
    dur_free = 2.4 if quick else 8.8
    s_free, tr_free = run_m37_simulation(
        M37SimConfig("H1_free_upright_attempt", "WB", 0.625, dur_free, "default_pd"),
        init_state_fn=lambda m, d, mt: _init_default_standing(m, d, mt, pitch_rad=0.0),
        external_pelvis_wrench_fn=lambda t: _vertical_cycle_900(t, 0.80),
        record_full_traces=True,
    )
    _save_npz_trace(out_dir, "H1_free_upright_attempt", "WB", 0.625, tr_free)
    ev_free = extract_mud_cycle_events(tr_free, dt_s=s_free.dt_s, fall_pelvis_z_m=0.35)
    free_rec = {
        "summary": s_free.to_dict(),
        "events": ev_free,
        "status": "FAILED_FALL_IN_FREE_WHOLE_BODY" if ev_free["fall_detected"] else "UPRIGHT",
    }

    # 3. Explicitly labeled assisted vertical-guide rig (10+ valid consecutive cycles in 8.8 s)
    dur_gui = 2.4 if quick else 8.8
    target_cycles = 2 if quick else 10
    gui_specs = [("WB", 5.0), ("WB", 2.5), ("WB", 1.25), ("WB", 0.625), ("EX", 0.625), ("EQ06", 0.625)]
    if not quick:
        gui_specs.extend([("WB", 0.3125), ("EX", 0.3125)])

    guided_recs: List[Dict[str, Any]] = []
    cycle_csv_rows: List[Dict[str, Any]] = []
    for method, dt_ms in gui_specs:
        s, tr = run_m37_simulation(
            M37SimConfig("H1_guided_rig", method, dt_ms, dur_gui, "default_pd"),
            init_state_fn=lambda m, d, mt: _init_default_standing(m, d, mt, pitch_rad=0.0),
            external_pelvis_wrench_state_fn=_guided_rig_wrench,
            record_full_traces=True,
        )
        _save_npz_trace(out_dir, "H1_guided_rig", method, dt_ms, tr)
        ev = extract_mud_cycle_events(tr, dt_s=s.dt_s, fall_pelvis_z_m=0.35)
        w_ext = tr["pelvis_ext_wrench"]
        max_xy_N = float(np.max(np.abs(w_ext[:, :2])))
        max_tau_Nm = float(np.max(np.abs(w_ext[:, 3:6])))
        passed_cycles = bool(
            (not ev["fall_detected"])
            and ev["valid_complete_cycles"] >= target_cycles
            and ev["all_airborne_zero_force"]
            and ev["all_history_released"]
        )
        rec = {
            "method": method,
            "dt_ms": dt_ms,
            "summary": s.to_dict(),
            "events": ev,
            "max_guide_xy_force_N": max_xy_N,
            "max_guide_attitude_torque_Nm": max_tau_Nm,
            "target_valid_cycles": target_cycles,
            "passed_valid_cycles_gate": passed_cycles,
        }
        guided_recs.append(rec)
        for c in ev["cycles"]:
            cycle_csv_rows.append({"method": method, "dt_ms": dt_ms, **c})

    if cycle_csv_rows:
        cyc_csv = out_dir / "r2_h1_guided_cycles.csv"
        with cyc_csv.open("w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(cycle_csv_rows[0].keys()))
            w.writeheader()
            w.writerows(cycle_csv_rows)

    return sanitize_json_value(
        {
            "H1_legacy_failed": legacy_rec,
            "H1_free_upright_attempt": free_rec,
            "H1_guided_rig": guided_recs,
            "guided_rig_parameters": {
                "vertical_cycle_N": {"push": -150.0, "pullout": +900.0, "reentry": -200.0, "period_s": 0.80},
                "xy_guide": {"kp_N_per_m": 400.0, "kd_Ns_per_m": 40.0},
                "attitude_guide": {"kp_Nm_per_rad": 200.0, "kd_Nms_per_rad": 20.0},
                "note": "Assisted vertical-guide testbench; NOT free whole-body. Mud params untouched, no hard bottom, no state reset.",
            },
        }
    )


# ---------------------------------------------------------------------------
# R3: Normal-Tangential Iteration Study (wb_max_pc_iters 10 vs 50)
# ---------------------------------------------------------------------------
def run_r3_iteration_study(out_dir: Path, actor: StandaloneDualActor, quick: bool = False) -> Dict[str, Any]:
    """Compare wb_max_pc_iters=10 vs 50 (tol=1e-4 N) on F, G, and H1_guided_rig."""
    dts = (5.0, 2.5, 0.625) if quick else (5.0, 2.5, 1.25, 0.625)
    dur_h1 = 1.6 if quick else 4.0  # 2 cycles quick, 5 cycles full for fast clear R3 comparison
    cases = [
        ("F_closed_loop", 0.40, "closed_loop", None, None, None),
        ("G_pullout_reentry", 0.80, "default_pd", lambda m, d, mt: _init_default_standing(m, d, mt, 0.0), lambda t: _pelvis_pullout_reentry_wrench(t, 0.80), None),
        ("H1_guided_rig", dur_h1, "default_pd", lambda m, d, mt: _init_default_standing(m, d, mt, 0.0), None, _guided_rig_wrench),
    ]

    comparisons: List[Dict[str, Any]] = []
    csv_rows: List[Dict[str, Any]] = []

    for cname, dur, cmode, init_fn, ext_fn, ext_state_fn in cases:
        for dt_ms in dts:
            res_pair: Dict[int, Dict[str, Any]] = {}
            for max_it in (10, 50):
                s, tr = run_m37_simulation(
                    M37SimConfig(cname, "WB", dt_ms, dur, cmode, wb_max_pc_iters=max_it, wb_pc_tol_N=1e-4),
                    init_state_fn=init_fn,
                    external_pelvis_wrench_fn=ext_fn,
                    external_pelvis_wrench_state_fn=ext_state_fn,
                    actor=actor if cmode == "closed_loop" else None,
                    record_full_traces=(dt_ms in (5.0, 2.5, 0.625)),
                )
                if tr:
                    _save_npz_trace(out_dir, f"R3_{cname}_it{max_it}", "WB", dt_ms, tr)
                res_pair[max_it] = {
                    "n_substeps": s.n_substeps_completed,
                    "pc_nonconverged_steps": s.pc_nonconverged_steps,
                    "pc_iters_max_used": s.pc_iters_max_used,
                    "pc_iters_mean_active": s.pc_iters_mean_active,
                    "pc_tan_residual_max_N": s.pc_tan_residual_max_N,
                    "pc_tan_residual_p95_N": s.pc_tan_residual_p95_N,
                    "v_pred_err_rms": s.v_pred_err_rms,
                    "v_pred_err_max": s.v_pred_err_max,
                    "visc_force_mismatch_rms_N": s.visc_force_mismatch_rms_N,
                    "visc_force_mismatch_max_N": s.visc_force_mismatch_max_N,
                    "max_sinkage_mm": s.max_sinkage_mm,
                    "peak_force_N": s.peak_force_N,
                    "net_impulse_Ns": s.net_impulse_Ns,
                    "final_pelvis_z_m": s.final_pelvis_z_m,
                    "mean_step_us": s.mean_step_us,
                    "wall_time_s": s.wall_time_s,
                }
            r10, r50 = res_pair[10], res_pair[50]
            comp = {
                "case": cname,
                "dt_ms": dt_ms,
                "iters_10": r10,
                "iters_50": r50,
                "delta_peak_force_N": abs(r50["peak_force_N"] - r10["peak_force_N"]),
                "delta_sinkage_mm": abs(r50["max_sinkage_mm"] - r10["max_sinkage_mm"]),
                "delta_visc_rms_N": r50["visc_force_mismatch_rms_N"] - r10["visc_force_mismatch_rms_N"],
                "cost_ratio_50_vs_10": r50["mean_step_us"] / max(r10["mean_step_us"], 1e-9),
            }
            comparisons.append(comp)
            csv_rows.append(
                {
                    "case": cname,
                    "dt_ms": dt_ms,
                    "nonconv_10": r10["pc_nonconverged_steps"],
                    "nonconv_50": r50["pc_nonconverged_steps"],
                    "max_iter_10": r10["pc_iters_max_used"],
                    "max_iter_50": r50["pc_iters_max_used"],
                    "tan_res_max_10_N": r10["pc_tan_residual_max_N"],
                    "tan_res_max_50_N": r50["pc_tan_residual_max_N"],
                    "visc_rms_10_N": r10["visc_force_mismatch_rms_N"],
                    "visc_rms_50_N": r50["visc_force_mismatch_rms_N"],
                    "peak_10_N": r10["peak_force_N"],
                    "peak_50_N": r50["peak_force_N"],
                    "sink_10_mm": r10["max_sinkage_mm"],
                    "sink_50_mm": r50["max_sinkage_mm"],
                    "us_10": r10["mean_step_us"],
                    "us_50": r50["mean_step_us"],
                }
            )

    csv_path = out_dir / "r3_iteration_study.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    return sanitize_json_value({"comparisons": comparisons, "csv_path": str(csv_path)})


# ---------------------------------------------------------------------------
# R5 & R6: Full 8-dt C/D/G (windowed) + B/E/F re-evaluation
# ---------------------------------------------------------------------------
def _run_case_with_windows(
    case_id: str,
    dt_ms_list: Sequence[float],
    duration_s: float,
    control_mode: str,
    out_dir: Path,
    init_state_fn: Optional[Callable[[mujoco.MjModel, mujoco.MjData, Dict[str, Any]], None]] = None,
    external_pelvis_wrench_fn: Optional[Callable[[float], np.ndarray]] = None,
    custom_targets_fn: Optional[Callable[[int, float], Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]] = None,
    actor: Optional[StandaloneDualActor] = None,
    window_mode: str = "none",  # "none", "C", "G"
    save_trace_dts: Sequence[float] = (5.0, 1.25, 0.625, 0.15625, 0.0390625),
) -> Dict[str, Any]:
    by_method: Dict[str, List[M37RunSummary]] = {}
    windows_by_method: Dict[str, List[Dict[str, Any]]] = {}
    event_checks_by_method: Dict[str, Dict[float, Dict[str, Any]]] = {}

    for method in ("EX", "EQ06", "WB"):
        runs: List[M37RunSummary] = []
        wins: List[Dict[str, Any]] = []
        ev_map: Dict[float, Dict[str, Any]] = {}
        for dt_ms in dt_ms_list:
            need_tr = (window_mode != "none") or (dt_ms in save_trace_dts)
            s, tr = run_m37_simulation(
                M37SimConfig(case_id=case_id, method=method, dt_ms=dt_ms, duration_s=duration_s, control_mode=control_mode),
                init_state_fn=init_state_fn,
                external_pelvis_wrench_fn=external_pelvis_wrench_fn,
                custom_targets_fn=custom_targets_fn,
                actor=actor,
                record_full_traces=need_tr,
            )
            runs.append(s)
            if dt_ms in save_trace_dts and tr:
                _save_npz_trace(out_dir, case_id, method, dt_ms, tr)
            if window_mode == "C" and tr:
                cw = analyze_exp_c_windows(tr, dt_s=s.dt_s, aligned_single_end_s=0.15)
                cw["dt_ms"] = dt_ms
                wins.append(cw)
            elif window_mode == "G" and tr:
                gw = analyze_exp_g_phases(tr, dt_s=s.dt_s)
                ev_map[dt_ms] = {"passed": gw["event_passed"], "reason": gw["event_reason"]}
                wins.append(
                    {
                        "dt_ms": dt_ms,
                        "event_passed": gw["event_passed"],
                        "event_reason": gw["event_reason"],
                        "first_entry_s": gw["event_summary"]["first_entry_s"],
                        "first_liftoff_s": gw["event_summary"]["first_liftoff_s"],
                        "first_reentry_s": gw["event_summary"]["first_reentry_s"],
                        "all_airborne_zero_force": gw["event_summary"]["all_airborne_zero_force"],
                        "all_history_released": gw["event_summary"]["all_history_released"],
                        "phase1_peak_force_N": gw["phase1_landing_0_0p25s"]["peak_force_N"],
                        "phase1_max_sinkage_mm": gw["phase1_landing_0_0p25s"]["max_sinkage_mm"],
                        "phase2_neg_impulse_Ns": gw["phase2_pullout_air_0p25_0p55s"]["neg_impulse_Ns"],
                        "phase3_peak_force_N": gw["phase3_reentry_0p55_0p80s"]["peak_force_N"],
                        "phase3_max_sinkage_mm": gw["phase3_reentry_0p55_0p80s"]["max_sinkage_mm"],
                        "phase3_net_impulse_Ns": gw["phase3_reentry_0p55_0p80s"]["net_impulse_Ns"],
                        "reentry_event_aligned": gw["reentry_event_aligned"],
                    }
                )
        by_method[method] = runs
        if wins:
            windows_by_method[method] = wins
        if ev_map:
            event_checks_by_method[method] = ev_map

    ex_ref, ex_rel, ex_info = check_ex_ref_reliability(by_method["EX"])
    gates_by_method: Dict[str, List[Dict[str, Any]]] = {}
    for method, runs in by_method.items():
        gates_by_method[method] = evaluate_m37_method_sweep(
            runs,
            ex_finest_ref=ex_ref,
            ex_ref_reliable=ex_rel,
            event_checks_by_dt=event_checks_by_method.get(method),
        )

    out: Dict[str, Any] = {
        "case_id": case_id,
        "ex_ref_check": ex_info,
        "runs": {m: [r.to_dict() for r in rs] for m, rs in by_method.items()},
        "gates": gates_by_method,
    }
    if window_mode == "C":
        out["windows_by_method"] = windows_by_method
    elif window_mode == "G":
        out["phases_by_method"] = windows_by_method
    return sanitize_json_value(out)


def run_r5_r6_full_matrix(out_dir: Path, actor: StandaloneDualActor, quick: bool = False) -> Dict[str, Any]:
    """Run R5 (C/D/G complete 8-dt grids + windowing) and R6 (B/E/F regression + full summary)."""
    dts = (5.0, 1.25, 0.625, 0.3125, 0.15625) if quick else M37_DT_MS_ALL
    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))

    # B_static_dual (also serves as exact D_pert_0 symmetric baseline!)
    print("[M3.7-R] R5/R6: Running B_static_dual (= D_pert_0)...", flush=True)
    res_b = _run_case_with_windows(
        "B_static_dual", dts, 0.40, "default_pd", out_dir,
        init_state_fn=lambda m, d, mt: _init_default_standing(m, d, mt, pitch_rad=0.0),
    )

    # C_eccentric left & right with single-foot vs full windowing
    print("[M3.7-R] R5: Running C_eccentric_left & right (8-dt + single-foot window)...", flush=True)
    res_cl = _run_case_with_windows(
        "C_eccentric_left", dts, 0.40, "custom_targets", out_dir,
        init_state_fn=_make_single_foot_eccentric_init("left"),
        custom_targets_fn=_make_single_foot_targets("left", meta),
        window_mode="C",
    )
    res_cr = _run_case_with_windows(
        "C_eccentric_right", dts, 0.40, "custom_targets", out_dir,
        init_state_fn=_make_single_foot_eccentric_init("right"),
        custom_targets_fn=_make_single_foot_targets("right", meta),
        window_mode="C",
    )

    # D perturbations: ALL 4 non-zero perturbations on full unified 8-dt grid
    print("[M3.7-R] R5: Running D perturbations (±1e-6, ±1e-3 rad on unified 8-dt grid)...", flush=True)
    res_d: Dict[str, Any] = {"D_pert_0_alias_of_B": res_b}
    for cid, ang in (
        ("D_pert_pos1e6", +1e-6),
        ("D_pert_neg1e6", -1e-6),
        ("D_pert_pos1e3", +1e-3),
        ("D_pert_neg1e3", -1e-3),
    ):
        res_d[cid] = _run_case_with_windows(
            cid, dts, 0.40, "default_pd", out_dir,
            init_state_fn=lambda m, d, mt, a=ang: _init_default_standing(m, d, mt, pitch_rad=a),
            save_trace_dts=(5.0, 0.625, 0.0390625) if not quick else (5.0, 0.625),
        )

    # G pullout-airborne-reentry on full 8-dt grid + Phase 1/2/3 split
    print("[M3.7-R] R5: Running G_pullout_reentry (8-dt + Phase 1/2/3 split)...", flush=True)
    res_g = _run_case_with_windows(
        "G_pullout_reentry", dts, 0.80, "default_pd", out_dir,
        init_state_fn=lambda m, d, mt: _init_default_standing(m, d, mt, pitch_rad=0.0),
        external_pelvis_wrench_fn=lambda t: _pelvis_pullout_reentry_wrench(t, 0.80),
        window_mode="G",
    )

    # E and F full regression on unified 8-dt grid
    print("[M3.7-R] R6: Running E_fixed_actions & F_closed_loop regression...", flush=True)
    res_e = _run_case_with_windows("E_fixed_actions", dts, 0.40, "fixed_actions", out_dir)
    res_f = _run_case_with_windows("F_closed_loop", dts, 0.40, "closed_loop", out_dir, actor=actor)

    return sanitize_json_value(
        {
            "B": res_b,
            "C": {"left": res_cl, "right": res_cr},
            "D": res_d,
            "E": res_e,
            "F": res_f,
            "G": res_g,
        }
    )
