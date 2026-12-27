"""Experiment E: Explicit viscous vs coupled semi-implicit viscous comparison.

Compares coarsest passing dt, stability ratios, discrete momentum closure, fine-dt
numerical proximity (explicitly distinguished from a mathematical proof of identical
limit), flat degeneracy, and mirror symmetry.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from mud_CPU_env.metrics import GateComparison, RunMetrics, sanitize_json_value


def _coarsest_passing_dt(gates: List[GateComparison]) -> Optional[float]:
    passing = [g.dt_ms for g in gates if g.pass_both_refs]
    return max(passing) if passing else None


def _finest_valid_pair_diff(
    exp_m: List[RunMetrics],
    exp_t: List[Dict[str, np.ndarray]],
    imp_m: List[RunMetrics],
    imp_t: List[Dict[str, np.ndarray]],
) -> Dict[str, Any]:
    """Compare explicit vs semi-implicit numerical proximity at the finest common valid dt."""
    by_dt_exp = {m.dt_ms: (m, tr) for m, tr in zip(exp_m, exp_t)}
    by_dt_imp = {m.dt_ms: (m, tr) for m, tr in zip(imp_m, imp_t)}
    common_dts = sorted(set(by_dt_exp.keys()) & set(by_dt_imp.keys()))
    for dt_ms in common_dts:
        me, te = by_dt_exp[dt_ms]
        mi, ti = by_dt_imp[dt_ms]
        if me.is_valid() and mi.is_valid():
            z_key = "z_deep_m" if "z_deep_m" in te else "z_m"
            f_key = "F_mud_z_step_applied_N" if "F_mud_z_step_applied_N" in te else "F_mud_z_N"
            z_max_diff_mm = float(np.max(np.abs(te[z_key] - ti[z_key])) * 1000.0)
            f_max_diff_N = float(np.max(np.abs(te[f_key] - ti[f_key])))
            out: Dict[str, Any] = {
                "dt_ms": dt_ms,
                "max_sinkage_diff_mm": abs(me.max_sinkage_mm - mi.max_sinkage_mm),
                "trace_max_z_diff_mm": z_max_diff_mm,
                "trace_max_F_step_applied_diff_N": f_max_diff_N,
                "peak_force_diff_N": abs(me.peak_force_N - mi.peak_force_N),
                "net_impulse_diff_Ns": abs(me.net_impulse_Ns - mi.net_impulse_Ns),
            }
            if "theta_rad" in te and "theta_rad" in ti:
                out["trace_max_theta_diff_deg"] = float(
                    np.rad2deg(np.max(np.abs(te["theta_rad"] - ti["theta_rad"])))
                )
                out["trace_max_phi_diff_deg"] = float(
                    np.rad2deg(np.max(np.abs(te["phi_rad"] - ti["phi_rad"])))
                )
            return out
    return {"dt_ms": None, "reason": "no_common_valid_dt"}


def build_exp_e_summary(exp_b: Dict[str, Any], exp_c: Dict[str, Any]) -> Dict[str, Any]:
    """Build structured Experiment E comparison and invariant checks."""
    comparisons: Dict[str, Any] = {}
    all_cases = list(exp_b.items()) + list(exp_c.items())

    for case_id, payload in all_cases:
        integs = payload["integrators"]
        exp_data = integs["explicit_viscous"]
        imp_data = integs["semi_implicit_viscous"]

        exp_diverged_dts = [m.dt_ms for m in exp_data["metrics"] if not m.is_valid()]
        imp_diverged_dts = [m.dt_ms for m in imp_data["metrics"] if not m.is_valid()]

        comparisons[case_id] = {
            "explicit_coarsest_pass_dt_ms": _coarsest_passing_dt(exp_data["gates"]),
            "semi_implicit_coarsest_pass_dt_ms": _coarsest_passing_dt(imp_data["gates"]),
            "explicit_invalid_dts_ms": exp_diverged_dts,
            "semi_implicit_invalid_dts_ms": imp_diverged_dts,
            "max_hc_over_m_at_5ms": exp_data["metrics"][0].max_hc_over_m,
            "max_hc_over_I_pitch_at_5ms": exp_data["metrics"][0].max_hc_over_I_pitch,
            "max_hc_over_I_roll_at_5ms": exp_data["metrics"][0].max_hc_over_I_roll,
            "finest_common_numerical_proximity": _finest_valid_pair_diff(
                exp_data["metrics"], exp_data["traces"], imp_data["metrics"], imp_data["traces"]
            ),
        }

    degeneracy_checks: Dict[str, Any] = {}
    for integ in ("explicit_viscous", "semi_implicit_viscous"):
        b_tr_list = exp_b["b_g1_mass"]["integrators"][integ]["traces"]
        c_tr_list = exp_c["c_flat_degeneracy"]["integrators"][integ]["traces"]
        b_m_list = exp_b["b_g1_mass"]["integrators"][integ]["metrics"]
        c_m_list = exp_c["c_flat_degeneracy"]["integrators"][integ]["metrics"]
        per_dt = []
        for mb, tb, mc, tc in zip(b_m_list, b_tr_list, c_m_list, c_tr_list):
            if mb.is_valid() and mc.is_valid():
                per_dt.append(
                    {
                        "dt_ms": mb.dt_ms,
                        "max_abs_z_diff_m": float(np.max(np.abs(tb["z_m"] - tc["z_c_m"]))),
                        "max_abs_F_step_applied_diff_N": float(
                            np.max(np.abs(tb["F_mud_z_step_applied_N"] - tc["F_mud_z_step_applied_N"]))
                        ),
                        "max_abs_theta_rad": float(np.max(np.abs(tc["theta_rad"]))),
                        "max_abs_phi_rad": float(np.max(np.abs(tc["phi_rad"]))),
                    }
                )
        degeneracy_checks[integ] = per_dt

    mirror_checks: Dict[str, Any] = {}
    for integ in ("explicit_viscous", "semi_implicit_viscous"):
        pos_m = exp_c["c_eccentric_pos"]["integrators"][integ]["metrics"]
        pos_t = exp_c["c_eccentric_pos"]["integrators"][integ]["traces"]
        mir_m = exp_c["c_eccentric_mirror"]["integrators"][integ]["metrics"]
        mir_t = exp_c["c_eccentric_mirror"]["integrators"][integ]["traces"]
        per_dt = []
        for mp, tp, mm, tm in zip(pos_m, pos_t, mir_m, mir_t):
            if mp.is_valid() and mm.is_valid():
                per_dt.append(
                    {
                        "dt_ms": mp.dt_ms,
                        "max_abs_zc_diff_m": float(np.max(np.abs(tp["z_c_m"] - tm["z_c_m"]))),
                        "max_abs_zdeep_diff_m": float(np.max(np.abs(tp["z_deep_m"] - tm["z_deep_m"]))),
                        "max_abs_F_step_applied_diff_N": float(
                            np.max(np.abs(tp["F_mud_z_step_applied_N"] - tm["F_mud_z_step_applied_N"]))
                        ),
                        "max_abs_theta_sum_rad": float(np.max(np.abs(tp["theta_rad"] + tm["theta_rad"]))),
                        "max_abs_phi_sum_rad": float(np.max(np.abs(tp["phi_rad"] + tm["phi_rad"]))),
                        "max_abs_tau_pitch_applied_sum_Nm": float(
                            np.max(np.abs(tp["tau_pitch_step_applied_Nm"] + tm["tau_pitch_step_applied_Nm"]))
                        ),
                        "max_abs_tau_roll_applied_sum_Nm": float(
                            np.max(np.abs(tp["tau_roll_step_applied_Nm"] + tm["tau_roll_step_applied_Nm"]))
                        ),
                    }
                )
            else:
                per_dt.append(
                    {
                        "dt_ms": mp.dt_ms,
                        "both_invalid": (not mp.is_valid()) and (not mm.is_valid()),
                        "pos_div_step": mp.divergence_step,
                        "mirror_div_step": mm.divergence_step,
                    }
                )
        mirror_checks[integ] = per_dt

    return sanitize_json_value(
        {
            "case_comparisons": comparisons,
            "flat_degeneracy_checks": degeneracy_checks,
            "mirror_symmetry_checks": mirror_checks,
        }
    )
