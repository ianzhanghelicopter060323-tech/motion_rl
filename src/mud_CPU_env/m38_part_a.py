"""M3.8 Part A: Reliable H1 Guided-Rig Reference & Complete 24-Row G Event Re-export.

A1:
  - Verifies existing M3.7-R r02 H1_guided_rig NPZ traces (WB 5/2.5/1.25/0.625/0.3125 ms,
    EX 0.625/0.3125 ms, EQ06 0.625 ms) using identical gentle guided-rig gains and 8.8 s excitation.
  - Runs missing fine references: WB 0.15625 ms and EX 0.15625 ms (and 0.078125 ms if required
    for EX reliability or evaluating 0.3125 ms with h/4).
  - Performs cycle-by-cycle verification (load -> pullout -> full airborne -> reentry load recovery,
    attitude, fall, airborne residual force, D4-A history reset).
  - Decomposes the WB 6350 N vs EX 7710 N peak difference into impact spikes vs per-cycle impulse.
  - Evaluates strict 4-gate convergence (vs h/2, h/4, reliable EX finest) distinguishing passing vs
    merely stable step sizes.

A2:
  - Re-exports ALL 24 rows (3 methods x 8 dts) of G_pullout_reentry under the revised depth-based
    event state machine (`analyze_exp_g_phases`), reusing verified r01 NPZ traces (15 files) and
    running the 9 missing dt traces (2.5, 0.3125, 0.078125 ms x 3 methods).
  - Reports Phase 1 (initial impact) and Phase 3 (reentry) peaks separately alongside unified
    4-gate, event, and iteration verdicts.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mud_CPU_env.m37_coupling import M37RunSummary, M37SimConfig, M37_DT_MS_ALL, run_m37_simulation
from mud_CPU_env.m37_experiments import (
    _init_default_standing,
    _pelvis_pullout_reentry_wrench,
    _save_npz_trace,
)
from mud_CPU_env.m37_gates import (
    M37_GATES,
    VERDICT_FAIL,
    VERDICT_INSUFFICIENT,
    VERDICT_PASS,
    check_ex_ref_reliability,
    compare_two_m37_runs,
    evaluate_m37_method_sweep,
)
from mud_CPU_env.m37r_events import analyze_exp_g_phases, extract_mud_cycle_events
from mud_CPU_env.m37r_experiments import _guided_rig_wrench, _summary_from_r01_csv_row
from mud_CPU_env.metrics import sanitize_json_value

REPO_ROOT = Path(__file__).resolve().parents[2]
M37R_R01_DIR = REPO_ROOT / "runs/g1_mud/m37r_5ae0f2/r01"
M37R_R02_DIR = REPO_ROOT / "runs/g1_mud/m37r_5ae0f2/r02"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _dt_tag(dt_ms: float) -> str:
    s = f"{dt_ms:.10g}".replace(".", "p")
    return f"dt_{s}ms"


def _load_npz_dict(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as npz:
        return {k: np.asarray(npz[k]) for k in npz.files}


def _summary_from_m37r_dict(d: Dict[str, Any]) -> M37RunSummary:
    flags = d.get("anomaly_flags", [])
    if isinstance(flags, str):
        flags = [x for x in flags.split(";") if x] if flags not in ("", "[]", "None") else []
    return M37RunSummary(
        case_id=str(d["case_id"]),
        method=str(d["method"]),
        dt_ms=float(d["dt_ms"]),
        dt_s=float(d["dt_s"]),
        duration_s=float(d["duration_s"]),
        n_substeps_target=int(d["n_substeps_target"]),
        n_substeps_completed=int(d["n_substeps_completed"]),
        is_finite=bool(d["is_finite"]),
        diverged=bool(d["diverged"]),
        terminated_early=bool(d["terminated_early"]),
        term_reason=str(d.get("term_reason", "none")),
        anomaly_flags=list(flags),
        max_ncon=int(d.get("max_ncon", 0)),
        mj_warning_count=int(d.get("mj_warning_count", 0)),
        wall_time_s=float(d.get("wall_time_s", 0.0)),
        mean_step_us=float(d.get("mean_step_us", 0.0)),
        first_contact_ms=None if d.get("first_contact_ms") is None else float(d["first_contact_ms"]),
        first_20ms_max_mud_force_N=float(d.get("first_20ms_max_mud_force_N", 0.0)),
        max_sinkage_mm=float(d.get("max_sinkage_mm", float("nan"))),
        peak_force_N=float(d.get("peak_force_N", float("nan"))),
        min_force_N=float(d.get("min_force_N", float("nan"))),
        net_impulse_Ns=float(d.get("net_impulse_Ns", float("nan"))),
        pos_impulse_Ns=float(d.get("pos_impulse_Ns", float("nan"))),
        neg_impulse_Ns=float(d.get("neg_impulse_Ns", float("nan"))),
        final_pelvis_z_m=float(d.get("final_pelvis_z_m", float("nan"))),
        last_0p2s_F_std_N=float(d.get("last_0p2s_F_std_N", float("nan"))),
        max_abs_foot_pitch_deg=float(d.get("max_abs_foot_pitch_deg", float("nan"))),
        max_abs_foot_roll_deg=float(d.get("max_abs_foot_roll_deg", float("nan"))),
        max_abs_foot_angvel_rad_s=float(d.get("max_abs_foot_angvel_rad_s", float("nan"))),
        max_abs_foot_torque_Nm=float(d.get("max_abs_foot_torque_Nm", float("nan"))),
        end_left_depth_mm=float(d.get("end_left_depth_mm", float("nan"))),
        end_right_depth_mm=float(d.get("end_right_depth_mm", float("nan"))),
        v_pred_err_rms=float(d.get("v_pred_err_rms", 0.0)),
        v_pred_err_p95=float(d.get("v_pred_err_p95", 0.0)),
        v_pred_err_max=float(d.get("v_pred_err_max", 0.0)),
        v_pred_worst_step=int(d.get("v_pred_worst_step", -1)),
        patch_vel_err_rms_mps=float(d.get("patch_vel_err_rms_mps", 0.0)),
        patch_vel_err_max_mps=float(d.get("patch_vel_err_max_mps", 0.0)),
        visc_force_mismatch_rms_N=float(d.get("visc_force_mismatch_rms_N", 0.0)),
        visc_force_mismatch_p95_N=float(d.get("visc_force_mismatch_p95_N", 0.0)),
        visc_force_mismatch_max_N=float(d.get("visc_force_mismatch_max_N", 0.0)),
        visc_force_worst_step=int(d.get("visc_force_worst_step", -1)),
        max_linear_res_norm=float(d.get("max_linear_res_norm", 0.0)),
        max_decomp_err_N=float(d.get("max_decomp_err_N", 0.0)),
        pc_nonconverged_steps=int(d.get("pc_nonconverged_steps", 0)),
        had_full_airborne_after_contact=bool(d.get("had_full_airborne_after_contact", False)),
        had_reentry_after_airborne=bool(d.get("had_reentry_after_airborne", False)),
        max_airborne_residual_force_N=float(d.get("max_airborne_residual_force_N", 0.0)),
        pc_iters_max_used=int(d.get("pc_iters_max_used", 0)),
        pc_iters_mean_active=float(d.get("pc_iters_mean_active", 0.0)),
        pc_tan_residual_max_N=float(d.get("pc_tan_residual_max_N", 0.0)),
        pc_tan_residual_p95_N=float(d.get("pc_tan_residual_p95_N", 0.0)),
        active_cstr_steps=int(d.get("active_cstr_steps", 0)),
        joint_limit_cstr_steps=int(d.get("joint_limit_cstr_steps", 0)),
    )


def verify_npz_matches_summary(trace: Dict[str, np.ndarray], summary: M37RunSummary) -> Dict[str, Any]:
    """Cross-check archived NPZ arrays against recorded M37RunSummary scalars."""
    dt_s = summary.dt_s
    fz = np.asarray(trace["F_mud_z_total_N"], dtype=np.float64)
    sink_mm = np.max(np.asarray(trace["foot_max_sinkage_m"], dtype=np.float64), axis=1) * 1000.0
    pelvis_z = np.asarray(trace["root_pos_w"][:, 2], dtype=np.float64)
    peak_diff = abs(float(np.max(fz)) - summary.peak_force_N)
    sink_diff = abs(float(np.max(sink_mm)) - summary.max_sinkage_mm)
    imp_diff = abs(float(np.sum(fz) * dt_s) - summary.net_impulse_Ns)
    pz_diff = abs(float(pelvis_z[-1]) - summary.final_pelvis_z_m)
    ok = (peak_diff < 1e-6) and (sink_diff < 1e-6) and (imp_diff < 1e-6) and (pz_diff < 1e-9)
    return sanitize_json_value(
        {
            "matched": ok,
            "n_steps_npz": int(len(fz)),
            "n_steps_summary": int(summary.n_substeps_completed),
            "peak_diff_N": peak_diff,
            "sink_diff_mm": sink_diff,
            "net_impulse_diff_Ns": imp_diff,
            "final_pelvis_z_diff_m": pz_diff,
        }
    )


def decompose_peak_vs_impulse_by_cycle(
    wb_ev: Dict[str, Any],
    ex_ev: Dict[str, Any],
    wb_trace: Dict[str, np.ndarray],
    ex_trace: Dict[str, np.ndarray],
    wb_dt_s: float,
    ex_dt_s: float,
) -> Dict[str, Any]:
    """Quantify why WB 0.625 ms peak (~6350 N) differs from EX fine peak (~7710 N) while impulse matches."""
    wb_cycles = wb_ev.get("cycles", [])
    ex_cycles = ex_ev.get("cycles", [])
    n_pair = min(len(wb_cycles), len(ex_cycles))
    per_cycle: List[Dict[str, Any]] = []
    for i in range(n_pair):
        wc, ec = wb_cycles[i], ex_cycles[i]
        pk_rel = (wc["peak_force_N"] - ec["peak_force_N"]) / max(abs(ec["peak_force_N"]), 1e-9)
        pos_rel = (wc["pos_impulse_Ns"] - ec["pos_impulse_Ns"]) / max(abs(ec["pos_impulse_Ns"]), 1e-9)
        neg_rel = (wc["neg_impulse_Ns"] - ec["neg_impulse_Ns"]) / max(abs(ec["neg_impulse_Ns"]), 1e-9)
        sink_diff = wc["max_sinkage_mm"] - ec["max_sinkage_mm"]
        per_cycle.append(
            {
                "cycle_index": i + 1,
                "wb_peak_N": wc["peak_force_N"],
                "ex_peak_N": ec["peak_force_N"],
                "peak_rel_diff": pk_rel,
                "wb_pos_impulse_Ns": wc["pos_impulse_Ns"],
                "ex_pos_impulse_Ns": ec["pos_impulse_Ns"],
                "pos_impulse_rel_diff": pos_rel,
                "wb_neg_impulse_Ns": wc["neg_impulse_Ns"],
                "ex_neg_impulse_Ns": ec["neg_impulse_Ns"],
                "neg_impulse_rel_diff": neg_rel,
                "wb_max_sinkage_mm": wc["max_sinkage_mm"],
                "ex_max_sinkage_mm": ec["max_sinkage_mm"],
                "sinkage_diff_mm": sink_diff,
            }
        )

    # Spike width analysis around global peak (how many ms force stays > 50% of global peak)
    def _spike_stats(tr: Dict[str, np.ndarray], dt_s: float) -> Dict[str, Any]:
        fz = np.asarray(tr["F_mud_z_total_N"], dtype=np.float64)
        t = np.asarray(tr["t_start_s"], dtype=np.float64)
        idx_pk = int(np.argmax(fz))
        pk = float(fz[idx_pk])
        # Local window +/- 20 ms around global peak
        win = (t >= t[idx_pk] - 0.020) & (t <= t[idx_pk] + 0.020)
        f_win = fz[win]
        above_half = f_win >= 0.5 * pk
        fwhm_ms = float(np.sum(above_half) * dt_s * 1000.0)
        win_impulse_Ns = float(np.sum(f_win) * dt_s)
        return {
            "global_peak_N": pk,
            "global_peak_time_s": float(t[idx_pk]),
            "fwhm_ms": fwhm_ms,
            "local_40ms_impulse_Ns": win_impulse_Ns,
        }

    wb_sp = _spike_stats(wb_trace, wb_dt_s)
    ex_sp = _spike_stats(ex_trace, ex_dt_s)
    local_imp_rel = (wb_sp["local_40ms_impulse_Ns"] - ex_sp["local_40ms_impulse_Ns"]) / max(
        abs(ex_sp["local_40ms_impulse_Ns"]), 1e-9
    )
    return sanitize_json_value(
        {
            "n_paired_cycles": n_pair,
            "per_cycle": per_cycle,
            "wb_global_spike": wb_sp,
            "ex_global_spike": ex_sp,
            "global_peak_rel_diff": (wb_sp["global_peak_N"] - ex_sp["global_peak_N"]) / max(abs(ex_sp["global_peak_N"]), 1e-9),
            "local_40ms_impulse_rel_diff": local_imp_rel,
            "mean_cycle_peak_rel_diff": float(np.mean([c["peak_rel_diff"] for c in per_cycle])) if per_cycle else float("nan"),
            "mean_cycle_pos_imp_rel_diff": float(np.mean([c["pos_impulse_rel_diff"] for c in per_cycle])) if per_cycle else float("nan"),
            "max_abs_cycle_sink_diff_mm": float(np.max([abs(c["sinkage_diff_mm"]) for c in per_cycle])) if per_cycle else float("nan"),
        }
    )


def run_part_a1_h1_reference(
    out_dir: Path,
    run_0p078125: bool = True,
) -> Dict[str, Any]:
    """Run Part A1: verify r02 H1_guided_rig NPZs and supplement 0.15625 ms (and 0.078125 ms) WB & EX."""
    out_dir.mkdir(parents=True, exist_ok=True)
    r02_summary_path = M37R_R02_DIR / "r02_summary.json"
    r02_data = json.loads(r02_summary_path.read_text(encoding="utf-8"))
    r02_h1_list = r02_data["R2"]["H1_guided_rig"]

    by_method: Dict[str, Dict[float, M37RunSummary]] = {"EX": {}, "WB": {}, "EQ06": {}}
    traces_by_key: Dict[Tuple[str, float], Dict[str, np.ndarray]] = {}
    events_by_key: Dict[Tuple[str, float], Dict[str, Any]] = {}
    provenance_by_key: Dict[Tuple[str, float], Dict[str, Any]] = {}

    # 1. Load & verify all existing r02 H1_guided_rig runs
    for item in r02_h1_list:
        method = str(item["method"])
        dt_ms = float(item["dt_ms"])
        s = _summary_from_m37r_dict(item["summary"])
        npz_path = M37R_R02_DIR / "traces" / "H1_guided_rig" / method / f"{_dt_tag(dt_ms)}.npz"
        tr = _load_npz_dict(npz_path)
        ver = verify_npz_matches_summary(tr, s)
        if not ver["matched"]:
            raise RuntimeError(f"r02 NPZ mismatch for H1_guided_rig {method} {dt_ms} ms: {ver}")
        ev = extract_mud_cycle_events(tr, dt_s=s.dt_s, fall_pelvis_z_m=0.35)
        by_method[method][dt_ms] = s
        traces_by_key[(method, dt_ms)] = tr
        events_by_key[(method, dt_ms)] = ev
        provenance_by_key[(method, dt_ms)] = {
            "source": "reused_m37r_r02",
            "npz_path": str(npz_path),
            "npz_sha256": _sha256_file(npz_path),
            "verification": ver,
        }

    # 2. Supplement WB & EX at 0.15625 ms (exact r02 gentle guided rig, 8.8 s)
    def _run_h1_point(method: str, dt_ms: float) -> Tuple[M37RunSummary, Dict[str, np.ndarray], Dict[str, Any]]:
        print(f"[M3.8 A1] Running H1_guided_rig {method} {dt_ms} ms (8.8 s)...", flush=True)
        s, tr = run_m37_simulation(
            M37SimConfig("H1_guided_rig", method, dt_ms, 8.8, "default_pd"),
            init_state_fn=lambda m, d, mt: _init_default_standing(m, d, mt, pitch_rad=0.0),
            external_pelvis_wrench_state_fn=_guided_rig_wrench,
            record_full_traces=True,
        )
        _save_npz_trace(out_dir, "H1_guided_rig", method, dt_ms, tr)
        npz_path = out_dir / "traces" / "H1_guided_rig" / method / f"{_dt_tag(dt_ms)}.npz"
        ev = extract_mud_cycle_events(tr, dt_s=s.dt_s, fall_pelvis_z_m=0.35)
        by_method[method][dt_ms] = s
        traces_by_key[(method, dt_ms)] = tr
        events_by_key[(method, dt_ms)] = ev
        provenance_by_key[(method, dt_ms)] = {
            "source": "new_m38_run",
            "npz_path": str(npz_path),
            "npz_sha256": _sha256_file(npz_path),
        }
        return s, tr, ev

    for m in ("EX", "WB"):
        _run_h1_point(m, 0.15625)

    # Check EX reliability after 0.15625 ms
    ex_ref_015, ex_rel_015, ex_info_015 = check_ex_ref_reliability(list(by_method["EX"].values()))
    print(f"[M3.8 A1] EX reliability at 0.15625 ms: reliable={ex_rel_015}, reason={ex_info_015.get('reason')}", flush=True)

    # Supplement 0.078125 ms if requested OR if EX not reliable yet (also needed to evaluate 0.3125 ms with h/4!)
    if run_0p078125 or (not ex_rel_015):
        for m in ("EX", "WB"):
            _run_h1_point(m, 0.078125)

    ex_ref, ex_rel, ex_info = check_ex_ref_reliability(list(by_method["EX"].values()))
    print(f"[M3.8 A1] Final EX reliability: reliable={ex_rel}, finest={ex_info.get('finest_dt_ms')} ms, reason={ex_info.get('reason')}", flush=True)

    # 3. Evaluate strict 4-gates + cycle events for EX, WB, EQ06
    gates_by_method: Dict[str, List[Dict[str, Any]]] = {}
    cycle_rows_csv: List[Dict[str, Any]] = []
    runs_rows_csv: List[Dict[str, Any]] = []

    for method in ("EX", "WB", "EQ06"):
        runs_list = sorted(by_method[method].values(), key=lambda r: r.dt_ms, reverse=True)
        ev_map: Dict[float, Dict[str, Any]] = {}
        for r in runs_list:
            ev = events_by_key[(method, r.dt_ms)]
            passed_ev = bool(
                (not ev["fall_detected"])
                and ev["valid_complete_cycles"] >= 10
                and ev["all_airborne_zero_force"]
                and ev["all_history_released"]
                and ev["last_reentry_load_recovered"]
            )
            ev_reason = None if passed_ev else (
                f"fall={ev['fall_detected']},cycles={ev['valid_complete_cycles']},"
                f"air_zero={ev['all_airborne_zero_force']},hist_rel={ev['all_history_released']}"
            )
            ev_map[r.dt_ms] = {"passed": passed_ev, "reason": ev_reason}
            for cyc in ev["cycles"]:
                cycle_rows_csv.append({"method": method, "dt_ms": r.dt_ms, **cyc})
        gates = evaluate_m37_method_sweep(
            runs_list,
            ex_finest_ref=ex_ref,
            ex_ref_reliable=ex_rel,
            event_checks_by_dt=ev_map,
        )
        gates_by_method[method] = gates
        g_by_dt = {float(g["dt_ms"]): g for g in gates}
        for r in runs_list:
            g = g_by_dt[r.dt_ms]
            ev = events_by_key[(method, r.dt_ms)]
            runs_rows_csv.append(
                {
                    "method": method,
                    "dt_ms": r.dt_ms,
                    "source": provenance_by_key[(method, r.dt_ms)]["source"],
                    "valid_cycles": ev["valid_complete_cycles"],
                    "fall_detected": ev["fall_detected"],
                    "all_airborne_zero_force": ev["all_airborne_zero_force"],
                    "all_history_released": ev["all_history_released"],
                    "max_sinkage_mm": r.max_sinkage_mm,
                    "peak_force_N": r.peak_force_N,
                    "min_force_N": r.min_force_N,
                    "net_impulse_Ns": r.net_impulse_Ns,
                    "neg_impulse_Ns": r.neg_impulse_Ns,
                    "final_pelvis_z_m": r.final_pelvis_z_m,
                    "max_abs_foot_pitch_deg": r.max_abs_foot_pitch_deg,
                    "max_abs_foot_roll_deg": r.max_abs_foot_roll_deg,
                    "pc_nonconverged_steps": r.pc_nonconverged_steps,
                    "v_pred_err_rms": r.v_pred_err_rms,
                    "visc_force_mismatch_max_N": r.visc_force_mismatch_max_N,
                    "numeric_verdict": g["numeric_verdict"],
                    "event_status": g["event_status"],
                    "iteration_status": g["iteration_status"],
                    "overall_verdict": g["overall_verdict"],
                    "status_reason": g["status_reason"] or "",
                    "mean_step_us": r.mean_step_us,
                    "wall_time_s": r.wall_time_s,
                }
            )

    # 4. Decompose WB 0.625 ms vs EX 0.3125 ms and vs finest EX
    finest_ex_dt = min(by_method["EX"].keys())
    decomp_vs_ex03125 = decompose_peak_vs_impulse_by_cycle(
        events_by_key[("WB", 0.625)],
        events_by_key[("EX", 0.3125)],
        traces_by_key[("WB", 0.625)],
        traces_by_key[("EX", 0.3125)],
        0.625e-3,
        0.3125e-3,
    )
    decomp_vs_ex_finest = decompose_peak_vs_impulse_by_cycle(
        events_by_key[("WB", 0.625)],
        events_by_key[("EX", finest_ex_dt)],
        traces_by_key[("WB", 0.625)],
        traces_by_key[("EX", finest_ex_dt)],
        0.625e-3,
        finest_ex_dt * 1e-3,
    )

    # Write CSVs
    runs_csv = out_dir / "part_a1_h1_summary.csv"
    with runs_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(runs_rows_csv[0].keys()))
        w.writeheader()
        w.writerows(runs_rows_csv)

    cyc_csv = out_dir / "part_a1_h1_cycles.csv"
    with cyc_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(cycle_rows_csv[0].keys()))
        w.writeheader()
        w.writerows(cycle_rows_csv)

    res = sanitize_json_value(
        {
            "rig_note": "Assisted gentle vertical-guide testbench (H1_guided_rig, 8.8 s); NOT autonomous standing.",
            "ex_reliability_at_0p15625": ex_info_015,
            "ex_reliability_final": ex_info,
            "gates_by_method": gates_by_method,
            "runs_table": runs_rows_csv,
            "provenance": {f"{m}_{dt}": v for (m, dt), v in provenance_by_key.items()},
            "peak_vs_impulse_wb0625_vs_ex03125": decomp_vs_ex03125,
            "peak_vs_impulse_wb0625_vs_ex_finest": decomp_vs_ex_finest,
            "runs_csv_path": str(runs_csv),
            "cycles_csv_path": str(cyc_csv),
        }
    )
    (out_dir / "part_a1_h1_reference.json").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    return res


def run_part_a2_g_24_events(out_dir: Path) -> Dict[str, Any]:
    """Re-export all 24 rows (3 methods x 8 dts) of G_pullout_reentry with revised depth-based events."""
    out_dir.mkdir(parents=True, exist_ok=True)
    g_r01_runs: Dict[str, Dict[float, M37RunSummary]] = {"EX": {}, "EQ06": {}, "WB": {}}
    with (M37R_R01_DIR / "m37r_all_runs.csv").open("r", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row["case_id"] == "G_pullout_reentry" and row["method"] in g_r01_runs:
                s = _summary_from_r01_csv_row(row)
                g_r01_runs[s.method][s.dt_ms] = s

    by_method: Dict[str, List[M37RunSummary]] = {"EX": [], "EQ06": [], "WB": []}
    phases_by_method: Dict[str, Dict[float, Dict[str, Any]]] = {"EX": {}, "EQ06": {}, "WB": {}}
    ev_checks_by_method: Dict[str, Dict[float, Dict[str, Any]]] = {"EX": {}, "EQ06": {}, "WB": {}}
    provenance: Dict[str, Dict[str, Any]] = {}

    for method in ("EX", "EQ06", "WB"):
        r01_by_dt = g_r01_runs[method]
        for dt_ms in M37_DT_MS_ALL:
            r01_npz = M37R_R01_DIR / "traces" / "G_pullout_reentry" / method / f"{_dt_tag(dt_ms)}.npz"
            if r01_npz.exists():
                tr = _load_npz_dict(r01_npz)
                s = r01_by_dt[dt_ms]
                ver = verify_npz_matches_summary(tr, s)
                if not ver["matched"]:
                    raise RuntimeError(f"r01 G NPZ mismatch for {method} {dt_ms} ms: {ver}")
                provenance[f"{method}_{dt_ms}"] = {
                    "source": "reused_m37r_r01_npz",
                    "npz_path": str(r01_npz),
                    "npz_sha256": _sha256_file(r01_npz),
                    "verification": ver,
                }
            else:
                print(f"[M3.8 A2] Running missing G trace {method} {dt_ms} ms (0.80 s)...", flush=True)
                s, tr = run_m37_simulation(
                    M37SimConfig("G_pullout_reentry", method, dt_ms, 0.80, "default_pd"),
                    init_state_fn=lambda m, d, mt: _init_default_standing(m, d, mt, pitch_rad=0.0),
                    external_pelvis_wrench_fn=lambda t: _pelvis_pullout_reentry_wrench(t, 0.80),
                    record_full_traces=True,
                )
                _save_npz_trace(out_dir, "G_pullout_reentry", method, dt_ms, tr)
                saved_npz = out_dir / "traces" / "G_pullout_reentry" / method / f"{_dt_tag(dt_ms)}.npz"
                # Cross-check against r01 scalar summary to verify exact reproducibility
                r01_s = r01_by_dt[dt_ms]
                repro_diff = {
                    "peak_diff_N": abs(s.peak_force_N - r01_s.peak_force_N),
                    "sink_diff_mm": abs(s.max_sinkage_mm - r01_s.max_sinkage_mm),
                    "net_imp_diff_Ns": abs(s.net_impulse_Ns - r01_s.net_impulse_Ns),
                    "pelvis_z_diff_m": abs(s.final_pelvis_z_m - r01_s.final_pelvis_z_m),
                }
                provenance[f"{method}_{dt_ms}"] = {
                    "source": "rerun_missing_r01_npz",
                    "npz_path": str(saved_npz),
                    "npz_sha256": _sha256_file(saved_npz),
                    "vs_r01_summary_diff": repro_diff,
                }

            gw = analyze_exp_g_phases(tr, dt_s=s.dt_s)
            by_method[method].append(s)
            phases_by_method[method][dt_ms] = gw
            ev_checks_by_method[method][dt_ms] = {"passed": gw["event_passed"], "reason": gw["event_reason"]}

    ex_ref, ex_rel, ex_info = check_ex_ref_reliability(by_method["EX"])
    rows_24: List[Dict[str, Any]] = []
    gates_by_method: Dict[str, List[Dict[str, Any]]] = {}

    for method in ("EX", "EQ06", "WB"):
        gates = evaluate_m37_method_sweep(
            by_method[method],
            ex_finest_ref=ex_ref,
            ex_ref_reliable=ex_rel,
            event_checks_by_dt=ev_checks_by_method[method],
        )
        gates_by_method[method] = gates
        g_map = {float(g["dt_ms"]): g for g in gates}
        s_map = {r.dt_ms: r for r in by_method[method]}
        for dt_ms in M37_DT_MS_ALL:
            s = s_map[dt_ms]
            g = g_map[dt_ms]
            gw = phases_by_method[method][dt_ms]
            ev = gw["event_summary"]
            re_al = gw.get("reentry_event_aligned") or {}
            rows_24.append(
                {
                    "method": method,
                    "dt_ms": dt_ms,
                    "source": provenance[f"{method}_{dt_ms}"]["source"],
                    "event_passed": gw["event_passed"],
                    "event_reason": gw["event_reason"] or "",
                    "first_entry_s": ev["first_entry_s"],
                    "first_liftoff_s": ev["first_liftoff_s"],
                    "first_reentry_s": ev["first_reentry_s"],
                    "all_airborne_zero_force": ev["all_airborne_zero_force"],
                    "all_history_released": ev["all_history_released"],
                    "phase1_initial_peak_N": gw["phase1_landing_0_0p25s"]["peak_force_N"],
                    "phase1_max_sinkage_mm": gw["phase1_landing_0_0p25s"]["max_sinkage_mm"],
                    "phase2_neg_impulse_Ns": gw["phase2_pullout_air_0p25_0p55s"]["neg_impulse_Ns"],
                    "phase3_reentry_peak_N": gw["phase3_reentry_0p55_0p80s"]["peak_force_N"],
                    "phase3_max_sinkage_mm": gw["phase3_reentry_0p55_0p80s"]["max_sinkage_mm"],
                    "reentry_aligned_peak_N": re_al.get("peak_force_N"),
                    "global_peak_N": s.peak_force_N,
                    "max_sinkage_mm": s.max_sinkage_mm,
                    "net_impulse_Ns": s.net_impulse_Ns,
                    "neg_impulse_Ns": s.neg_impulse_Ns,
                    "final_pelvis_z_m": s.final_pelvis_z_m,
                    "pc_nonconverged_steps": s.pc_nonconverged_steps,
                    "numeric_verdict": g["numeric_verdict"],
                    "event_status": g["event_status"],
                    "iteration_status": g["iteration_status"],
                    "overall_verdict": g["overall_verdict"],
                    "recommended_pass": g["recommended_pass"],
                    "status_reason": g["status_reason"] or "",
                }
            )

    csv_path = out_dir / "part_a2_g_24_events.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows_24[0].keys()))
        w.writeheader()
        w.writerows(rows_24)

    res = sanitize_json_value(
        {
            "total_rows": len(rows_24),
            "ex_ref_check": ex_info,
            "rows_24": rows_24,
            "gates_by_method": gates_by_method,
            "provenance": provenance,
            "csv_path": str(csv_path),
        }
    )
    (out_dir / "part_a2_g_24_events.json").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    return res
