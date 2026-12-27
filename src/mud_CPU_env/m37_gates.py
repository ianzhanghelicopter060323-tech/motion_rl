"""M3.7 / M3.7-R strict convergence gates & EX fine-reference comparison.

Rules (M3.7-R R1):
  - Never substitute True when EX reference is missing or unreliable.
  - Distinguish three verdicts explicitly: PASS, FAIL, INSUFFICIENT_EVIDENCE.
  - Require exact halving ratio (2.0 within tol), matching case_id & duration_s,
    valid runs (finite, non-diverged, not terminated early), and reliable EX finest pair.
  - Near-zero net impulse (< 1.0 N*s) NEVER auto-passes (marked INSUFFICIENT_EVIDENCE).
  - Report numeric 4-gates, event completion, iteration convergence, and physical validity
    separately; non-converged WB iterations or incomplete events prevent unconditional PASS.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from mud_CPU_env.m37_coupling import M37RunSummary
from mud_CPU_env.metrics import sanitize_json_value

M37_GATES: Dict[str, float] = {
    "max_sinkage_diff_mm": 1.0,
    "max_peak_force_rel_diff": 0.05,
    "max_net_impulse_rel_diff": 0.02,
    "max_final_pelvis_z_diff_mm": 2.0,
    "max_last_0p2s_std_N": 40.0,
    "net_impulse_near_zero_Ns": 1.0,
    "halving_ratio_tol": 1e-6,
    "duration_tol_s": 1e-6,
}

VERDICT_PASS = "PASS"
VERDICT_FAIL = "FAIL"
VERDICT_INSUFFICIENT = "INSUFFICIENT_EVIDENCE"


def _same_case_and_window(a: M37RunSummary, b: M37RunSummary, gates: Dict[str, float] = M37_GATES) -> Tuple[bool, Optional[str]]:
    if a.case_id != b.case_id:
        return False, f"case_id_mismatch({a.case_id}!={b.case_id})"
    if abs(float(a.duration_s) - float(b.duration_s)) > gates["duration_tol_s"]:
        return False, f"duration_mismatch({a.duration_s}!={b.duration_s})"
    if a.n_substeps_completed != a.n_substeps_target or b.n_substeps_completed != b.n_substeps_target:
        return False, "incomplete_substeps"
    return True, None


def compare_two_m37_runs(
    cand: M37RunSummary,
    ref: M37RunSummary,
    gates: Dict[str, float] = M37_GATES,
    require_same_case: bool = True,
) -> Dict[str, Any]:
    """Compare candidate run against a reference run under M3.7 thresholds (near-zero never auto-passes)."""
    if not cand.is_valid() or not ref.is_valid():
        return sanitize_json_value(
            {
                "ref_method": ref.method,
                "ref_dt_ms": ref.dt_ms,
                "valid_pair": False,
                "verdict": VERDICT_FAIL,
                "reject_reason": "invalid_candidate_or_ref",
                "pass_4gates": False,
                "pass_5gates_with_std": False,
            }
        )

    if require_same_case:
        ok_win, win_reason = _same_case_and_window(cand, ref, gates=gates)
        if not ok_win:
            return sanitize_json_value(
                {
                    "ref_method": ref.method,
                    "ref_dt_ms": ref.dt_ms,
                    "valid_pair": False,
                    "verdict": VERDICT_INSUFFICIENT,
                    "reject_reason": win_reason,
                    "pass_4gates": False,
                    "pass_5gates_with_std": False,
                }
            )

    sink_diff = abs(cand.max_sinkage_mm - ref.max_sinkage_mm)
    peak_denom = abs(ref.peak_force_N)
    peak_rel = (abs(cand.peak_force_N - ref.peak_force_N) / peak_denom) if peak_denom > 1e-9 else float("inf")

    net_abs_diff = abs(cand.net_impulse_Ns - ref.net_impulse_Ns)
    near_zero_net = abs(ref.net_impulse_Ns) < gates["net_impulse_near_zero_Ns"]
    net_rel = None if near_zero_net else (net_abs_diff / abs(ref.net_impulse_Ns))

    pelvis_diff_mm = abs(cand.final_pelvis_z_m - ref.final_pelvis_z_m) * 1000.0
    std_ok = (cand.last_0p2s_F_std_N <= gates["max_last_0p2s_std_N"]) and (ref.last_0p2s_F_std_N <= gates["max_last_0p2s_std_N"])

    p_sink = sink_diff <= gates["max_sinkage_diff_mm"]
    p_peak = peak_rel <= gates["max_peak_force_rel_diff"]
    # Near-zero net impulse: report absolute error separately and NEVER auto-pass
    p_net = (not near_zero_net) and (net_rel is not None) and (net_rel <= gates["max_net_impulse_rel_diff"])
    p_pelvis = pelvis_diff_mm <= gates["max_final_pelvis_z_diff_mm"]
    p4 = bool(p_sink and p_peak and p_net and p_pelvis)

    if p4:
        verdict = VERDICT_PASS
        reject_reason = None
    elif near_zero_net and p_sink and p_peak and p_pelvis:
        verdict = VERDICT_INSUFFICIENT
        reject_reason = "near_zero_net_impulse_undecided"
    else:
        verdict = VERDICT_FAIL
        reasons = []
        if not p_sink:
            reasons.append(f"sink_diff={sink_diff:.3f}mm>{gates['max_sinkage_diff_mm']}")
        if not p_peak:
            reasons.append(f"peak_rel={peak_rel:.4f}>{gates['max_peak_force_rel_diff']}")
        if near_zero_net:
            reasons.append("near_zero_net_impulse")
        elif not p_net:
            reasons.append(f"net_rel={net_rel:.4f}>{gates['max_net_impulse_rel_diff']}")
        if not p_pelvis:
            reasons.append(f"pelvis_diff={pelvis_diff_mm:.3f}mm>{gates['max_final_pelvis_z_diff_mm']}")
        reject_reason = ";".join(reasons)

    return sanitize_json_value(
        {
            "ref_method": ref.method,
            "ref_dt_ms": ref.dt_ms,
            "valid_pair": True,
            "verdict": verdict,
            "reject_reason": reject_reason,
            "max_sinkage_diff_mm": sink_diff,
            "peak_force_rel_diff": peak_rel,
            "net_impulse_abs_diff_Ns": net_abs_diff,
            "net_impulse_rel_diff": net_rel,
            "net_impulse_near_zero": near_zero_net,
            "neg_impulse_abs_diff_Ns": abs(cand.neg_impulse_Ns - ref.neg_impulse_Ns),
            "final_pelvis_z_diff_mm": pelvis_diff_mm,
            "cand_last_0p2s_F_std_N": cand.last_0p2s_F_std_N,
            "ref_last_0p2s_F_std_N": ref.last_0p2s_F_std_N,
            "std_diag_pass_40N": std_ok,
            "pass_sink": p_sink,
            "pass_peak": p_peak,
            "pass_net": p_net,
            "pass_pelvis": p_pelvis,
            "pass_4gates": p4,
            "pass_5gates_with_std": bool(p4 and std_ok),
        }
    )


def check_ex_ref_reliability(
    ex_runs: Sequence[M37RunSummary],
    gates: Dict[str, float] = M37_GATES,
) -> Tuple[Optional[M37RunSummary], bool, Dict[str, Any]]:
    """Verify the two finest EX runs are adjacent halving, valid, same case/window, and pass 4 gates."""
    ordered = sorted(ex_runs, key=lambda r: r.dt_ms)
    if len(ordered) < 2:
        return None, False, sanitize_json_value({"reliable": False, "reason": "fewer_than_two_ex_runs"})

    finest, second = ordered[0], ordered[1]
    if not (finest.is_valid() and second.is_valid()):
        return None, False, sanitize_json_value(
            {
                "reliable": False,
                "reason": "invalid_finest_or_second_ex_run",
                "finest_dt_ms": finest.dt_ms,
                "second_finest_dt_ms": second.dt_ms,
            }
        )

    ok_win, win_reason = _same_case_and_window(second, finest, gates=gates)
    if not ok_win:
        return None, False, sanitize_json_value(
            {
                "reliable": False,
                "reason": win_reason,
                "finest_dt_ms": finest.dt_ms,
                "second_finest_dt_ms": second.dt_ms,
            }
        )

    ratio = second.dt_ms / finest.dt_ms if finest.dt_ms > 0 else float("inf")
    if abs(ratio - 2.0) > gates["halving_ratio_tol"]:
        return None, False, sanitize_json_value(
            {
                "reliable": False,
                "reason": f"ex_finest_pair_not_adjacent_halving(ratio={ratio:.6g})",
                "finest_dt_ms": finest.dt_ms,
                "second_finest_dt_ms": second.dt_ms,
            }
        )

    diff = compare_two_m37_runs(second, finest, gates=gates)
    reliable = bool(diff["valid_pair"] and diff["pass_4gates"])
    return (
        finest if reliable else None,
        reliable,
        sanitize_json_value(
            {
                "reliable": reliable,
                "reason": None if reliable else f"ex_finest_pair_failed_4gates({diff.get('reject_reason')})",
                "finest_dt_ms": finest.dt_ms,
                "second_finest_dt_ms": second.dt_ms,
                "adjacent_diff": diff,
            }
        ),
    )


def evaluate_m37_method_sweep(
    runs: Sequence[M37RunSummary],
    ex_finest_ref: Optional[M37RunSummary] = None,
    ex_ref_reliable: bool = False,
    gates: Dict[str, float] = M37_GATES,
    event_checks_by_dt: Optional[Dict[float, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Evaluate self-convergence (vs h/2 & h/4) and accuracy vs reliable EX finest reference.

    Strict R1 semantics:
      - Missing/unreliable EX reference NEVER defaults to True; yields INSUFFICIENT_EVIDENCE.
      - Missing h/2 or h/4 or wrong halving ratio yields INSUFFICIENT_EVIDENCE (unless cand invalid -> FAIL).
      - Event completion, iteration convergence, and physical validity are tracked separately.
    """
    ordered = sorted(runs, key=lambda r: r.dt_ms, reverse=True)
    n = len(ordered)
    out: List[Dict[str, Any]] = []

    ex_ref_usable = bool(ex_finest_ref is not None and ex_ref_reliable and ex_finest_ref.is_valid())

    for i, cand in enumerate(ordered):
        phys_valid = cand.is_valid()
        physical_status = VERDICT_PASS if phys_valid else VERDICT_FAIL

        # Iteration status (for WB)
        if cand.method == "WB":
            iter_status = VERDICT_PASS if int(cand.pc_nonconverged_steps) == 0 else VERDICT_FAIL
            iter_reason = None if iter_status == VERDICT_PASS else f"pc_nonconverged_steps={cand.pc_nonconverged_steps}"
        else:
            iter_status = "NOT_APPLICABLE"
            iter_reason = None

        # Event status (optional per-dt hook)
        ev_info = event_checks_by_dt.get(cand.dt_ms) if event_checks_by_dt is not None else None
        if ev_info is None:
            event_status = "NOT_APPLICABLE"
            event_reason = None
        else:
            event_status = VERDICT_PASS if bool(ev_info.get("passed", False)) else VERDICT_FAIL
            event_reason = ev_info.get("reason")

        # Compare against EX finest reference if usable
        vs_ex = None
        if ex_ref_usable and ex_finest_ref is not None:
            vs_ex = compare_two_m37_runs(cand, ex_finest_ref, gates=gates)

        # Find h/2 and h/4 references
        has_both_refs = False
        r2_ok = False
        r4_ok = False
        p2: Optional[Dict[str, Any]] = None
        p4: Optional[Dict[str, Any]] = None
        if i + 2 < n:
            r2, r4 = ordered[i + 1], ordered[i + 2]
            r2_ok = abs(cand.dt_ms / r2.dt_ms - 2.0) <= gates["halving_ratio_tol"]
            r4_ok = abs(r2.dt_ms / r4.dt_ms - 2.0) <= gates["halving_ratio_tol"]
            has_both_refs = bool(r2_ok and r4_ok)
            p2 = (
                compare_two_m37_runs(cand, r2, gates=gates)
                if r2_ok
                else {"valid_pair": False, "verdict": VERDICT_INSUFFICIENT, "reject_reason": "ratio_mismatch", "pass_4gates": False}
            )
            p4 = (
                compare_two_m37_runs(cand, r4, gates=gates)
                if (r2_ok and r4_ok)
                else {"valid_pair": False, "verdict": VERDICT_INSUFFICIENT, "reject_reason": "ratio_mismatch", "pass_4gates": False}
            )

        pass_self = bool(phys_valid and has_both_refs and p2 is not None and p4 is not None and p2["pass_4gates"] and p4["pass_4gates"])
        pass_ex = bool(phys_valid and ex_ref_usable and vs_ex is not None and vs_ex["pass_4gates"])

        # Strict numeric 4-gate verdict (NO fallback to True when EX ref missing/unreliable!)
        numeric_reasons: List[str] = []
        if not phys_valid:
            numeric_verdict = VERDICT_FAIL
            numeric_reasons.append(f"invalid_candidate(term={cand.term_reason},div={cand.diverged},fin={cand.is_finite})")
        else:
            # Check explicit numeric failures first
            self_failed = bool(
                (p2 is not None and p2.get("verdict") == VERDICT_FAIL)
                or (p4 is not None and p4.get("verdict") == VERDICT_FAIL)
            )
            ex_failed = bool(vs_ex is not None and vs_ex.get("verdict") == VERDICT_FAIL)
            if self_failed or ex_failed:
                numeric_verdict = VERDICT_FAIL
                if p2 is not None and p2.get("verdict") == VERDICT_FAIL:
                    numeric_reasons.append(f"h2_fail:{p2.get('reject_reason')}")
                if p4 is not None and p4.get("verdict") == VERDICT_FAIL:
                    numeric_reasons.append(f"h4_fail:{p4.get('reject_reason')}")
                if vs_ex is not None and vs_ex.get("verdict") == VERDICT_FAIL:
                    numeric_reasons.append(f"ex_fail:{vs_ex.get('reject_reason')}")
            elif not has_both_refs:
                numeric_verdict = VERDICT_INSUFFICIENT
                numeric_reasons.append("missing_or_nonhalving_h2_h4_refs")
            elif not ex_ref_usable:
                numeric_verdict = VERDICT_INSUFFICIENT
                numeric_reasons.append("missing_or_unreliable_ex_ref")
            elif (
                (p2 is not None and p2.get("verdict") == VERDICT_INSUFFICIENT)
                or (p4 is not None and p4.get("verdict") == VERDICT_INSUFFICIENT)
                or (vs_ex is not None and vs_ex.get("verdict") == VERDICT_INSUFFICIENT)
            ):
                numeric_verdict = VERDICT_INSUFFICIENT
                for tag, pair in (("h2", p2), ("h4", p4), ("ex", vs_ex)):
                    if pair is not None and pair.get("verdict") == VERDICT_INSUFFICIENT:
                        numeric_reasons.append(f"{tag}_insufficient:{pair.get('reject_reason')}")
            elif pass_self and pass_ex:
                numeric_verdict = VERDICT_PASS
            else:
                numeric_verdict = VERDICT_FAIL
                numeric_reasons.append("unclassified_numeric_failure")

        pass_all_4gates = bool(numeric_verdict == VERDICT_PASS)

        # Overall recommendation verdict combining physical, numeric, event, and iteration checks
        overall_reasons: List[str] = list(numeric_reasons)
        if event_status == VERDICT_FAIL:
            overall_reasons.append(f"event_fail:{event_reason}")
        if iter_status == VERDICT_FAIL:
            overall_reasons.append(f"iter_fail:{iter_reason}")

        if physical_status == VERDICT_FAIL or numeric_verdict == VERDICT_FAIL or event_status == VERDICT_FAIL or iter_status == VERDICT_FAIL:
            overall_verdict = VERDICT_FAIL
        elif numeric_verdict == VERDICT_INSUFFICIENT:
            overall_verdict = VERDICT_INSUFFICIENT
        else:
            overall_verdict = VERDICT_PASS

        out.append(
            sanitize_json_value(
                {
                    "case_id": cand.case_id,
                    "method": cand.method,
                    "dt_ms": cand.dt_ms,
                    "candidate_valid": phys_valid,
                    "has_both_refs": has_both_refs,
                    "ex_ref_usable": ex_ref_usable,
                    "pass_self_4gates": pass_self,
                    "pass_vs_ex_4gates": pass_ex,
                    "pass_all_4gates": pass_all_4gates,
                    "numeric_verdict": numeric_verdict,
                    "physical_status": physical_status,
                    "event_status": event_status,
                    "event_reason": event_reason,
                    "iteration_status": iter_status,
                    "iteration_reason": iter_reason,
                    "overall_verdict": overall_verdict,
                    "recommended_pass": bool(overall_verdict == VERDICT_PASS),
                    "status_reason": ";".join(overall_reasons) if overall_reasons else None,
                    "vs_half": p2,
                    "vs_quarter": p4,
                    "vs_ex_ref": vs_ex,
                }
            )
        )
    return out
