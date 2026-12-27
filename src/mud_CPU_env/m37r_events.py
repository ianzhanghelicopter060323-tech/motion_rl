"""M3.7-R R2/R5 strict event extraction state machine & phase decomposition.

Features:
  - Independent event extraction from foot sinkage, active mud contact, normal mud force,
    D4-A channel history (q_thix, z_max), and pelvis height.
  - Explicit fall detection (pelvis_z < 0.35 m): any data after fall_time_s is strictly
    excluded from valid cycle counting.
  - Hysteresis state machine (AIRBORNE -> LOADED -> PULLOUT -> AIRBORNE_CLEARED -> REENTERED)
    preventing threshold-jitter double counting.
  - Per-cycle table: touchdown, pullout, liftoff, reentry, suction negative impulse,
    airborne max residual force, D4-A history release check, peak force, max sinkage,
    pelvis height, attitude, and cycle-to-cycle drift.
  - Phase splitters for Experiment G (landing vs pullout/airborne vs reentry) and
    Experiment C (actual single-foot support window vs full 0.40 s window).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from mud_CPU_env.metrics import sanitize_json_value


def extract_mud_cycle_events(
    trace: Dict[str, np.ndarray],
    dt_s: float,
    fall_pelvis_z_m: float = 0.35,
    load_force_thresh_N: float = 50.0,
    pullout_suction_thresh_N: float = -10.0,
    min_airborne_s: float = 0.005,
    contact_depth_eps_m: float = 0.0,
) -> Dict[str, Any]:
    """Extract physically valid push-pull-airborne-reentry cycles from a MuJoCo M3.7 trace.

    Does NOT assume external wrench period == valid cycles.
    Excludes all samples at or after the first fall (pelvis_z < fall_pelvis_z_m).
    """
    t = np.asarray(trace["t_start_s"], dtype=np.float64)
    n = len(t)
    if n == 0:
        return sanitize_json_value(
            {
                "n_steps": 0,
                "fall_detected": False,
                "fall_time_s": None,
                "valid_complete_cycles": 0,
                "cycles": [],
                "first_entry_s": None,
                "first_liftoff_s": None,
                "first_reentry_s": None,
            }
        )

    F_tot = np.asarray(trace["F_mud_z_total_N"], dtype=np.float64)
    sink = np.asarray(trace["foot_max_sinkage_m"], dtype=np.float64)  # (N, 2)
    max_sink = np.max(sink, axis=1)
    pelvis_z = np.asarray(trace["root_pos_w"][:, 2], dtype=np.float64)

    has_q = "max_q_thix" in trace
    has_s = "max_s_suction" in trace
    has_xi = "min_xi" in trace
    max_q = np.asarray(trace["max_q_thix"], dtype=np.float64) if has_q else None
    max_s = np.asarray(trace["max_s_suction"], dtype=np.float64) if has_s else None
    min_xi = np.asarray(trace["min_xi"], dtype=np.float64) if has_xi else None

    foot_pitch_deg = np.abs(np.asarray(trace["foot_pitch_deg"], dtype=np.float64)) if "foot_pitch_deg" in trace else None
    foot_roll_deg = np.abs(np.asarray(trace["foot_roll_deg"], dtype=np.float64)) if "foot_roll_deg" in trace else None

    # 1. Fall detection
    fall_idx_arr = np.where(pelvis_z < fall_pelvis_z_m)[0]
    fall_detected = bool(len(fall_idx_arr) > 0)
    fall_idx = int(fall_idx_arr[0]) if fall_detected else n
    fall_time_s = float(t[fall_idx]) if fall_detected else None

    # 2. Strict state machine over upright prefix [0, fall_idx)
    # States:
    #   0: INIT_AIR (before first mud contact)
    #   1: IN_MUD_LOADED (foot in mud, loaded)
    #   2: PULLOUT_SEEN (saw suction or unloading while in mud)
    #   3: AIRBORNE_PENDING (both feet d <= eps, accumulating min_airborne_s)
    #   4: AIRBORNE_CONFIRMED (both feet cleanly airborne for >= min_airborne_s)
    min_air_steps = max(2, int(round(min_airborne_s / dt_s)))
    state = 0
    air_run_start = -1
    air_run_len = 0

    cycles: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None

    first_entry_s: Optional[float] = None
    first_liftoff_s: Optional[float] = None
    first_reentry_s: Optional[float] = None

    def _start_cycle(idx: int) -> Dict[str, Any]:
        return {
            "cycle_index": len(cycles) + 1,
            "entry_idx": idx,
            "entry_s": float(t[idx]),
            "pullout_start_idx": None,
            "pullout_start_s": None,
            "liftoff_idx": None,
            "liftoff_s": None,
            "reentry_idx": None,
            "reentry_s": None,
            "loaded_confirmed": False,
        }

    def _finalize_cycle(c: Dict[str, Any], reentry_idx: int) -> Dict[str, Any]:
        i0 = int(c["entry_idx"])
        i_lo = int(c["liftoff_idx"])
        i_re = int(reentry_idx)
        # Active mud phase [i0, i_lo), airborne phase [i_lo, i_re)
        sl_mud = slice(i0, max(i0 + 1, i_lo))
        sl_air = slice(i_lo, max(i_lo + 1, i_re))
        sl_all = slice(i0, max(i0 + 1, i_re + 1))

        f_mud = F_tot[sl_mud]
        neg_imp = float(np.sum(np.minimum(f_mud, 0.0)) * dt_s)
        pos_imp = float(np.sum(np.maximum(f_mud, 0.0)) * dt_s)
        air_res_F = float(np.max(np.abs(F_tot[sl_air]))) if i_re > i_lo else 0.0
        air_max_d = float(np.max(max_sink[sl_air])) if i_re > i_lo else 0.0
        air_q_max = float(np.max(np.abs(max_q[sl_air]))) if (has_q and i_re > i_lo) else None
        air_s_max = float(np.max(np.abs(max_s[sl_air]))) if (has_s and i_re > i_lo) else None
        air_xi_min = float(np.min(min_xi[sl_air])) if (has_xi and i_re > i_lo) else None
        hist_released_ok: Optional[bool] = None
        if has_q and has_s and has_xi and i_re > i_lo:
            hist_released_ok = bool(air_q_max == 0.0 and air_s_max == 0.0 and abs(air_xi_min - 1.0) <= 1e-12 and air_res_F == 0.0)
        elif has_q and i_re > i_lo:
            hist_released_ok = bool(air_q_max == 0.0 and air_res_F == 0.0)
        elif i_re > i_lo:
            hist_released_ok = bool(air_res_F == 0.0 and air_max_d <= contact_depth_eps_m)

        return {
            "cycle_index": c["cycle_index"],
            "entry_s": c["entry_s"],
            "pullout_start_s": c["pullout_start_s"],
            "liftoff_s": c["liftoff_s"],
            "reentry_s": float(t[i_re]),
            "airborne_duration_s": float(t[i_re] - c["liftoff_s"]),
            "peak_force_N": float(np.max(f_mud)),
            "min_force_N": float(np.min(f_mud)),
            "pos_impulse_Ns": pos_imp,
            "neg_impulse_Ns": neg_imp,
            "max_sinkage_mm": float(np.max(max_sink[sl_mud]) * 1000.0),
            "airborne_max_residual_F_N": air_res_F,
            "airborne_max_q_thix": air_q_max,
            "airborne_max_s_suction": air_s_max,
            "airborne_min_xi": air_xi_min,
            "history_released_ok": hist_released_ok,
            "min_pelvis_z_m": float(np.min(pelvis_z[sl_all])),
            "end_pelvis_z_m": float(pelvis_z[i_re]),
            "max_abs_foot_pitch_deg": float(np.max(foot_pitch_deg[sl_all])) if foot_pitch_deg is not None else None,
            "max_abs_foot_roll_deg": float(np.max(foot_roll_deg[sl_all])) if foot_roll_deg is not None else None,
        }

    for i in range(fall_idx):
        in_mud = bool(max_sink[i] > contact_depth_eps_m)
        fz = float(F_tot[i])

        if state == 0:
            if in_mud:
                first_entry_s = float(t[i])
                cur = _start_cycle(i)
                if fz >= load_force_thresh_N:
                    cur["loaded_confirmed"] = True
                state = 1
        elif state == 1:
            assert cur is not None
            if in_mud:
                if fz >= load_force_thresh_N:
                    cur["loaded_confirmed"] = True
                if fz <= pullout_suction_thresh_N:
                    if cur["pullout_start_idx"] is None:
                        cur["pullout_start_idx"] = i
                        cur["pullout_start_s"] = float(t[i])
                    state = 2
            else:
                # Transitioned directly to airborne without strong negative suction (e.g., EQ06 weak suction)
                air_run_start = i
                air_run_len = 1
                state = 3
        elif state == 2:
            assert cur is not None
            if not in_mud:
                air_run_start = i
                air_run_len = 1
                state = 3
            else:
                if fz >= load_force_thresh_N:
                    cur["loaded_confirmed"] = True
        elif state == 3:
            assert cur is not None
            if not in_mud:
                air_run_len += 1
                if air_run_len >= min_air_steps:
                    cur["liftoff_idx"] = air_run_start
                    cur["liftoff_s"] = float(t[air_run_start])
                    if first_liftoff_s is None:
                        first_liftoff_s = float(t[air_run_start])
                    state = 4
            else:
                # Jitter back into mud before confirmed airborne
                air_run_start = -1
                air_run_len = 0
                state = 2 if cur["pullout_start_idx"] is not None else 1
        elif state == 4:
            assert cur is not None
            if in_mud:
                # Re-entry! Complete this cycle and immediately open the next cycle
                if first_reentry_s is None:
                    first_reentry_s = float(t[i])
                if cur["loaded_confirmed"]:
                    cycles.append(_finalize_cycle(cur, i))
                cur = _start_cycle(i)
                if fz >= load_force_thresh_N:
                    cur["loaded_confirmed"] = True
                state = 1

    # Also check whether the last reentry recovered load (>= load_force_thresh_N) after final reentry
    last_reentry_load_recovered = False
    if cycles:
        last_re_s = cycles[-1]["reentry_s"]
        after_mask = (t >= last_re_s) & (np.arange(n) < fall_idx)
        if np.any(after_mask):
            last_reentry_load_recovered = bool(np.max(F_tot[after_mask]) >= load_force_thresh_N)

    # Drift summary across valid cycles (cycle 2 vs last cycle, and cycle 1 vs last cycle)
    cycle_sinks = [c["max_sinkage_mm"] for c in cycles]
    cycle_peaks = [c["peak_force_N"] for c in cycles]
    drift_sink_c2_last = abs(cycle_sinks[-1] - cycle_sinks[1]) if len(cycle_sinks) >= 2 else None
    drift_peak_c2_last = abs(cycle_peaks[-1] - cycle_peaks[1]) if len(cycle_peaks) >= 2 else None
    all_airborne_zero_force = all(c["airborne_max_residual_F_N"] == 0.0 for c in cycles) if cycles else False
    all_history_released = all(c["history_released_ok"] is True for c in cycles) if cycles else False

    return sanitize_json_value(
        {
            "n_steps": n,
            "upright_steps": fall_idx,
            "fall_detected": fall_detected,
            "fall_time_s": fall_time_s,
            "final_pelvis_z_m": float(pelvis_z[-1]),
            "min_pelvis_z_upright_m": float(np.min(pelvis_z[: max(1, fall_idx)])),
            "first_entry_s": first_entry_s,
            "first_liftoff_s": first_liftoff_s,
            "first_reentry_s": first_reentry_s,
            "valid_complete_cycles": len(cycles),
            "last_reentry_load_recovered": last_reentry_load_recovered,
            "all_airborne_zero_force": all_airborne_zero_force,
            "all_history_released": all_history_released,
            "cycle_drift_sink_c2_last_mm": drift_sink_c2_last,
            "cycle_drift_peak_c2_last_N": drift_peak_c2_last,
            "cycles": cycles,
        }
    )


def analyze_exp_g_phases(trace: Dict[str, np.ndarray], dt_s: float) -> Dict[str, Any]:
    """Split Experiment G (0.80 s) into initial landing, pullout/airborne, and reentry phases."""
    ev = extract_mud_cycle_events(trace, dt_s=dt_s, fall_pelvis_z_m=0.35)
    t = np.asarray(trace["t_start_s"], dtype=np.float64)
    F_tot = np.asarray(trace["F_mud_z_total_N"], dtype=np.float64)
    sink_mm = np.max(np.asarray(trace["foot_max_sinkage_m"], dtype=np.float64), axis=1) * 1000.0
    pelvis_z = np.asarray(trace["root_pos_w"][:, 2], dtype=np.float64)

    # Fixed time-window splits for apples-to-apples comparison across dt/methods:
    #   Phase 1 (landing + push): [0.00, 0.25)
    #   Phase 2 (pullout + airborne): [0.25, 0.55)
    #   Phase 3 (reentry + reload): [0.55, 0.80]
    m1 = t < 0.25
    m2 = (t >= 0.25) & (t < 0.55)
    m3 = t >= 0.55

    def _window_stats(mask: np.ndarray) -> Dict[str, Any]:
        if not np.any(mask):
            return {"peak_force_N": 0.0, "min_force_N": 0.0, "max_sinkage_mm": 0.0, "net_impulse_Ns": 0.0, "neg_impulse_Ns": 0.0}
        f = F_tot[mask]
        return {
            "peak_force_N": float(np.max(f)),
            "min_force_N": float(np.min(f)),
            "max_sinkage_mm": float(np.max(sink_mm[mask])),
            "net_impulse_Ns": float(np.sum(f) * dt_s),
            "neg_impulse_Ns": float(np.sum(np.minimum(f, 0.0)) * dt_s),
            "end_pelvis_z_m": float(pelvis_z[mask][-1]),
        }

    # Event-aligned reentry stats (from actual first_reentry_s to end)
    reentry_event_stats = None
    has_reentry = bool(ev["valid_complete_cycles"] >= 1 and ev["first_reentry_s"] is not None)
    if has_reentry:
        m_re = t >= float(ev["first_reentry_s"])
        reentry_event_stats = _window_stats(m_re)

    # Event completion gate for G: must have entry, liftoff (airborne zero force), and reentry with load recovery, no fall
    passed_events = bool(
        (not ev["fall_detected"])
        and ev["valid_complete_cycles"] >= 1
        and ev["last_reentry_load_recovered"]
        and ev["all_airborne_zero_force"]
    )
    reason = None
    if not passed_events:
        rs = []
        if ev["fall_detected"]:
            rs.append(f"fall_at_{ev['fall_time_s']:.4f}s")
        if ev["valid_complete_cycles"] < 1:
            rs.append("no_complete_pullout_airborne_reentry")
        elif not ev["last_reentry_load_recovered"]:
            rs.append("reentry_load_not_recovered")
        if ev["valid_complete_cycles"] >= 1 and not ev["all_airborne_zero_force"]:
            rs.append("nonzero_airborne_residual_force")
        reason = ";".join(rs)

    return sanitize_json_value(
        {
            "event_summary": ev,
            "event_passed": passed_events,
            "event_reason": reason,
            "phase1_landing_0_0p25s": _window_stats(m1),
            "phase2_pullout_air_0p25_0p55s": _window_stats(m2),
            "phase3_reentry_0p55_0p80s": _window_stats(m3),
            "reentry_event_aligned": reentry_event_stats,
        }
    )


def analyze_exp_c_windows(trace: Dict[str, np.ndarray], dt_s: float, aligned_single_end_s: float = 0.15) -> Dict[str, Any]:
    """Split Experiment C (0.40 s) into actual single-foot support window, aligned [0, 0.15s], and full 0.40s."""
    t = np.asarray(trace["t_start_s"], dtype=np.float64)
    F_tot = np.asarray(trace["F_mud_z_total_N"], dtype=np.float64)
    sink = np.asarray(trace["foot_max_sinkage_m"], dtype=np.float64)  # (N, 2)
    pelvis_z = np.asarray(trace["root_pos_w"][:, 2], dtype=np.float64)

    both_in = (sink[:, 0] > 1e-6) & (sink[:, 1] > 1e-6)
    any_in = (sink[:, 0] > 1e-6) | (sink[:, 1] > 1e-6)
    dual_indices = np.where(both_in)[0]
    first_dual_s = float(t[dual_indices[0]]) if len(dual_indices) > 0 else None
    n_dual_steps = int(np.sum(both_in))
    n_single_steps = int(np.sum(any_in & (~both_in)))

    def _stats(mask: np.ndarray) -> Dict[str, Any]:
        if not np.any(mask):
            return {"peak_force_N": 0.0, "min_force_N": 0.0, "max_sinkage_mm": 0.0, "net_impulse_Ns": 0.0, "end_pelvis_z_m": float(pelvis_z[0])}
        f = F_tot[mask]
        return {
            "peak_force_N": float(np.max(f)),
            "min_force_N": float(np.min(f)),
            "max_sinkage_mm": float(np.max(sink[mask]) * 1000.0),
            "net_impulse_Ns": float(np.sum(f) * dt_s),
            "end_pelvis_z_m": float(pelvis_z[mask][-1]),
        }

    m_actual_single = (t < first_dual_s) if first_dual_s is not None else np.ones(len(t), dtype=bool)
    m_aligned_single = t < aligned_single_end_s
    m_full = np.ones(len(t), dtype=bool)

    return sanitize_json_value(
        {
            "first_dual_contact_s": first_dual_s,
            "n_single_foot_steps": n_single_steps,
            "n_dual_foot_steps": n_dual_steps,
            "n_total_steps": len(t),
            "actual_single_foot_window": _stats(m_actual_single),
            "aligned_0_0p15s_window": _stats(m_aligned_single),
            "full_0p40s_window": _stats(m_full),
        }
    )
