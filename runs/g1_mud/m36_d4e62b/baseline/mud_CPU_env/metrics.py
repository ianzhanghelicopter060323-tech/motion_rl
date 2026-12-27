"""Metrics, impulse integration, oscillation diagnostics, strict JSON, and dt-gate evaluation.

Pre-declared engineering convergence gates (against BOTH h/2 and h/4):
  - max sinkage difference <= 1.0 mm
  - peak vertical force relative difference <= 5.0%
  - net vertical impulse relative difference <= 2.0%
    (when |net_impulse_ref| < NET_IMPULSE_NEAR_ZERO_NS, normalized by total_abs_impulse_ref
    and explicitly flagged as near_zero_net_impulse=True)
  - Strict successive halving required (dt/dt_half == 2, dt_half/dt_quarter == 2);
    skipped/missing levels and non-finite or diverged runs are strictly rejected.
  - Angles (pitch/roll) and negative impulse are reported separately alongside the gates.
  - For dynamic benches (B, C), primary force/impulse metrics use the length-N solver
    actual applied step force; nodal constitutive force is kept only as reference.
  - Strict JSON serialization: non-finite floats (NaN/Inf) are sanitized to None (`null`)
    and `allow_nan=False` is enforced everywhere.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_DT_MS: Tuple[float, ...] = (
    5.0,
    2.5,
    1.25,
    0.625,
    0.3125,
    0.15625,
    0.078125,
)

ENGINEERING_GATES: Dict[str, float] = {
    "max_sinkage_diff_mm": 1.0,
    "max_peak_force_rel_diff": 0.05,
    "max_net_impulse_rel_diff": 0.02,
    "net_impulse_near_zero_threshold_Ns": 1.0,
    "halving_ratio_tol": 1e-6,
}


def sanitize_json_value(obj: Any) -> Any:
    """Recursively convert numpy types and replace NaN/Inf floats with None for strict JSON."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [sanitize_json_value(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(v) for v in obj]
    return obj


def trapz_integral(t: np.ndarray, y: np.ndarray) -> float:
    """Trapezoidal integral of y(t) over t."""
    if len(t) < 2:
        return 0.0
    dt = np.diff(t)
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * dt))


def piecewise_linear_negative_integral(t: np.ndarray, y: np.ndarray) -> float:
    """Exact integral of min(y(t), 0) assuming piecewise-linear y(t) between samples."""
    if len(t) < 2:
        return 0.0
    total = 0.0
    for k in range(len(t) - 1):
        h = float(t[k + 1] - t[k])
        y0 = float(y[k])
        y1 = float(y[k + 1])
        if y0 <= 0.0 and y1 <= 0.0:
            total += 0.5 * (y0 + y1) * h
        elif y0 < 0.0 < y1:
            frac = -y0 / (y1 - y0)
            total += 0.5 * y0 * (frac * h)
        elif y1 < 0.0 < y0:
            frac = -y1 / (y0 - y1)
            total += 0.5 * y1 * (frac * h)
    return float(total)


def piecewise_linear_abs_integral(t: np.ndarray, y: np.ndarray) -> float:
    """Exact integral of |y(t)| assuming piecewise-linear y(t) between samples."""
    if len(t) < 2:
        return 0.0
    total = 0.0
    for k in range(len(t) - 1):
        h = float(t[k + 1] - t[k])
        y0 = float(y[k])
        y1 = float(y[k + 1])
        if (y0 >= 0.0 and y1 >= 0.0) or (y0 <= 0.0 and y1 <= 0.0):
            total += 0.5 * (abs(y0) + abs(y1)) * h
        else:
            frac = abs(y0) / (abs(y0) + abs(y1))
            total += 0.5 * abs(y0) * (frac * h) + 0.5 * abs(y1) * ((1.0 - frac) * h)
    return float(total)


def count_oscillation_reversals(x: np.ndarray, tol: float = 1e-6) -> int:
    """Count sign reversals in first differences dx[k] = x[k+1] - x[k] above tolerance."""
    if len(x) < 3 or not np.all(np.isfinite(x)):
        return 0
    dx = np.diff(x)
    signs = np.zeros_like(dx, dtype=np.int8)
    signs[dx > tol] = 1
    signs[dx < -tol] = -1
    nz = signs[signs != 0]
    if len(nz) < 2:
        return 0
    return int(np.sum(nz[:-1] * nz[1:] < 0))


@dataclass
class RunMetrics:
    case_id: str
    integrator: str
    dt_ms: float
    dt_s: float
    duration_s: float
    n_steps: int
    is_finite: bool
    diverged: bool
    anomaly_flags: List[str] = field(default_factory=list)
    divergence_step: Optional[int] = None
    divergence_time_s: Optional[float] = None
    force_source: str = "nodal_prescribed"  # "nodal_prescribed" (A) or "step_applied" (B, C)
    max_sinkage_mm: float = float("nan")
    max_center_sinkage_mm: float = float("nan")
    final_sinkage_mm: float = float("nan")
    peak_force_N: float = float("nan")
    min_force_N: float = float("nan")
    net_impulse_Ns: float = float("nan")
    neg_impulse_Ns: float = float("nan")
    total_abs_impulse_Ns: float = float("nan")
    nodal_peak_force_N: Optional[float] = None
    nodal_net_impulse_Ns: Optional[float] = None
    nodal_neg_impulse_Ns: Optional[float] = None
    max_step_lin_mom_err_Ns: float = 0.0
    cum_lin_mom_err_Ns: float = 0.0
    max_step_pitch_ang_mom_err_Nms: float = 0.0
    cum_pitch_ang_mom_err_Nms: float = 0.0
    max_step_roll_ang_mom_err_Nms: float = 0.0
    cum_roll_ang_mom_err_Nms: float = 0.0
    max_abs_pitch_deg: float = 0.0
    max_abs_roll_deg: float = 0.0
    final_pitch_deg: float = 0.0
    final_roll_deg: float = 0.0
    max_abs_tau_pitch_Nm: float = 0.0
    max_abs_tau_roll_Nm: float = 0.0
    vel_reversal_count: int = 0
    force_reversal_count: int = 0
    max_hc_over_m: float = 0.0
    max_hc_over_I_pitch: float = 0.0
    max_hc_over_I_roll: float = 0.0

    def is_valid(self) -> bool:
        return self.is_finite and (not self.diverged) and (len(self.anomaly_flags) == 0)

    def to_dict(self) -> Dict[str, Any]:
        return sanitize_json_value(asdict(self))


@dataclass
class PairwiseDiff:
    ref_dt_ms: float
    ratio: float
    valid_pair: bool
    reject_reason: Optional[str]
    max_sinkage_diff_mm: Optional[float]
    peak_force_rel_diff: Optional[float]
    net_impulse_abs_diff_Ns: Optional[float]
    net_impulse_rel_diff: Optional[float]
    net_impulse_near_zero: bool
    neg_impulse_abs_diff_Ns: Optional[float]
    neg_impulse_rel_diff: Optional[float]
    max_abs_pitch_diff_deg: Optional[float]
    max_abs_roll_diff_deg: Optional[float]
    common_grid_z_rmse_mm: Optional[float]
    common_grid_F_rmse_N: Optional[float]
    pass_sinkage: bool
    pass_peak_force: bool
    pass_net_impulse: bool
    pass_all: bool

    def to_dict(self) -> Dict[str, Any]:
        return sanitize_json_value(asdict(self))


@dataclass
class GateComparison:
    case_id: str
    integrator: str
    dt_ms: float
    candidate_valid: bool
    has_both_refs: bool
    pass_both_refs: bool
    reject_reasons: List[str]
    vs_half: Optional[PairwiseDiff]
    vs_quarter: Optional[PairwiseDiff]

    def to_dict(self) -> Dict[str, Any]:
        return sanitize_json_value(asdict(self))


def compute_common_grid_rmse(
    t_coarse: np.ndarray,
    y_coarse: np.ndarray,
    t_fine: np.ndarray,
    y_fine: np.ndarray,
    tol: float = 1e-9,
) -> Optional[float]:
    """Compute RMSE on exact overlapping nodal timestamps (no interpolation masking)."""
    if not (np.all(np.isfinite(y_coarse)) and np.all(np.isfinite(y_fine))):
        return None
    if len(t_coarse) < 2 or len(t_fine) < 2:
        return None
    n_c = len(t_coarse) - 1
    n_f = len(t_fine) - 1
    if n_f % n_c != 0:
        return None
    stride = n_f // n_c
    t_f_sub = t_fine[::stride]
    if len(t_f_sub) != len(t_coarse) or float(np.max(np.abs(t_f_sub - t_coarse))) > tol:
        return None
    diff = y_coarse - y_fine[::stride]
    return float(np.sqrt(np.mean(diff * diff)))


def compute_step_interval_mean_rmse(
    f_step_coarse: np.ndarray,
    f_step_fine: np.ndarray,
) -> Optional[float]:
    """Compare length-N_c coarse applied step forces against block-averaged fine step forces."""
    if not (np.all(np.isfinite(f_step_coarse)) and np.all(np.isfinite(f_step_fine))):
        return None
    n_c = len(f_step_coarse)
    n_f = len(f_step_fine)
    if n_c < 1 or n_f < n_c or (n_f % n_c != 0):
        return None
    stride = n_f // n_c
    f_fine_avg = f_step_fine.reshape(n_c, stride).mean(axis=1)
    diff = f_step_coarse - f_fine_avg
    return float(np.sqrt(np.mean(diff * diff)))


def compare_pair(
    cand: RunMetrics,
    ref: RunMetrics,
    cand_traces: Optional[Dict[str, np.ndarray]] = None,
    ref_traces: Optional[Dict[str, np.ndarray]] = None,
    expected_ratio: float = 2.0,
    gates: Dict[str, float] = ENGINEERING_GATES,
) -> PairwiseDiff:
    """Compare a candidate run against a single finer reference run."""
    ratio = cand.dt_ms / ref.dt_ms if ref.dt_ms > 0.0 else float("inf")
    if abs(ratio - expected_ratio) > gates["halving_ratio_tol"]:
        return PairwiseDiff(
            ref_dt_ms=ref.dt_ms,
            ratio=ratio,
            valid_pair=False,
            reject_reason=f"step_ratio_mismatch: got {ratio:.6f}, expected {expected_ratio:.1f}",
            max_sinkage_diff_mm=None,
            peak_force_rel_diff=None,
            net_impulse_abs_diff_Ns=None,
            net_impulse_rel_diff=None,
            net_impulse_near_zero=False,
            neg_impulse_abs_diff_Ns=None,
            neg_impulse_rel_diff=None,
            max_abs_pitch_diff_deg=None,
            max_abs_roll_diff_deg=None,
            common_grid_z_rmse_mm=None,
            common_grid_F_rmse_N=None,
            pass_sinkage=False,
            pass_peak_force=False,
            pass_net_impulse=False,
            pass_all=False,
        )

    if not cand.is_valid() or not ref.is_valid():
        reasons = []
        if not cand.is_valid():
            reasons.append(f"candidate_invalid(finite={cand.is_finite},div={cand.diverged},flags={cand.anomaly_flags})")
        if not ref.is_valid():
            reasons.append(f"ref_invalid(finite={ref.is_finite},div={ref.diverged},flags={ref.anomaly_flags})")
        return PairwiseDiff(
            ref_dt_ms=ref.dt_ms,
            ratio=ratio,
            valid_pair=False,
            reject_reason="; ".join(reasons),
            max_sinkage_diff_mm=None,
            peak_force_rel_diff=None,
            net_impulse_abs_diff_Ns=None,
            net_impulse_rel_diff=None,
            net_impulse_near_zero=False,
            neg_impulse_abs_diff_Ns=None,
            neg_impulse_rel_diff=None,
            max_abs_pitch_diff_deg=None,
            max_abs_roll_diff_deg=None,
            common_grid_z_rmse_mm=None,
            common_grid_F_rmse_N=None,
            pass_sinkage=False,
            pass_peak_force=False,
            pass_net_impulse=False,
            pass_all=False,
        )

    sink_diff = abs(cand.max_sinkage_mm - ref.max_sinkage_mm)
    peak_denom = max(abs(ref.peak_force_N), 1e-12)
    peak_rel = abs(cand.peak_force_N - ref.peak_force_N) / peak_denom

    net_abs_diff = abs(cand.net_impulse_Ns - ref.net_impulse_Ns)
    near_zero = abs(ref.net_impulse_Ns) < gates["net_impulse_near_zero_threshold_Ns"]
    if near_zero:
        denom_net = max(ref.total_abs_impulse_Ns, 1e-12)
        net_rel = net_abs_diff / denom_net
    else:
        net_rel = net_abs_diff / abs(ref.net_impulse_Ns)

    neg_abs_diff = abs(cand.neg_impulse_Ns - ref.neg_impulse_Ns)
    neg_rel = (
        (neg_abs_diff / abs(ref.neg_impulse_Ns))
        if abs(ref.neg_impulse_Ns) > 1e-9
        else (0.0 if neg_abs_diff <= 1e-12 else float("inf"))
    )

    pitch_diff = abs(cand.max_abs_pitch_deg - ref.max_abs_pitch_deg)
    roll_diff = abs(cand.max_abs_roll_deg - ref.max_abs_roll_deg)

    z_rmse_mm: Optional[float] = None
    f_rmse_N: Optional[float] = None
    if cand_traces is not None and ref_traces is not None:
        z_key = "z_deep_m" if "z_deep_m" in cand_traces else "z_m"
        if z_key in cand_traces and z_key in ref_traces:
            z_rmse = compute_common_grid_rmse(
                cand_traces["t_s"], cand_traces[z_key], ref_traces["t_s"], ref_traces[z_key]
            )
            if z_rmse is not None:
                z_rmse_mm = z_rmse * 1000.0
        if "F_mud_z_step_applied_N" in cand_traces and "F_mud_z_step_applied_N" in ref_traces:
            f_rmse_N = compute_step_interval_mean_rmse(
                cand_traces["F_mud_z_step_applied_N"], ref_traces["F_mud_z_step_applied_N"]
            )
        elif "F_mud_z_N" in cand_traces and "F_mud_z_N" in ref_traces:
            f_rmse_N = compute_common_grid_rmse(
                cand_traces["t_s"], cand_traces["F_mud_z_N"], ref_traces["t_s"], ref_traces["F_mud_z_N"]
            )

    p_sink = sink_diff <= gates["max_sinkage_diff_mm"]
    p_peak = peak_rel <= gates["max_peak_force_rel_diff"]
    p_net = net_rel <= gates["max_net_impulse_rel_diff"]
    p_all = p_sink and p_peak and p_net

    return PairwiseDiff(
        ref_dt_ms=ref.dt_ms,
        ratio=ratio,
        valid_pair=True,
        reject_reason=None,
        max_sinkage_diff_mm=sink_diff,
        peak_force_rel_diff=peak_rel,
        net_impulse_abs_diff_Ns=net_abs_diff,
        net_impulse_rel_diff=net_rel,
        net_impulse_near_zero=near_zero,
        neg_impulse_abs_diff_Ns=neg_abs_diff,
        neg_impulse_rel_diff=neg_rel if math.isfinite(neg_rel) else None,
        max_abs_pitch_diff_deg=pitch_diff,
        max_abs_roll_diff_deg=roll_diff,
        common_grid_z_rmse_mm=z_rmse_mm,
        common_grid_F_rmse_N=f_rmse_N,
        pass_sinkage=p_sink,
        pass_peak_force=p_peak,
        pass_net_impulse=p_net,
        pass_all=p_all,
    )


def evaluate_dt_sweep(
    metrics_list: Sequence[RunMetrics],
    traces_list: Optional[Sequence[Dict[str, np.ndarray]]] = None,
    gates: Dict[str, float] = ENGINEERING_GATES,
) -> List[GateComparison]:
    """Evaluate strict dual-reference (h/2 and h/4) convergence gates across a dt sweep."""
    indexed = list(enumerate(metrics_list))
    indexed.sort(key=lambda pair: pair[1].dt_ms, reverse=True)
    ordered_m = [m for _, m in indexed]
    ordered_t = [traces_list[i] for i, _ in indexed] if traces_list is not None else [None] * len(ordered_m)

    results: List[GateComparison] = []
    n = len(ordered_m)
    for i, cand in enumerate(ordered_m):
        reject_reasons: List[str] = []
        if not cand.is_valid():
            reject_reasons.append(
                f"candidate_invalid(finite={cand.is_finite},div={cand.diverged},flags={cand.anomaly_flags})"
            )

        if i + 2 >= n:
            reject_reasons.append("insufficient_finer_references_for_h2_and_h4")
            results.append(
                GateComparison(
                    case_id=cand.case_id,
                    integrator=cand.integrator,
                    dt_ms=cand.dt_ms,
                    candidate_valid=cand.is_valid(),
                    has_both_refs=False,
                    pass_both_refs=False,
                    reject_reasons=reject_reasons,
                    vs_half=None,
                    vs_quarter=None,
                )
            )
            continue

        ref_half = ordered_m[i + 1]
        ref_quarter = ordered_m[i + 2]
        diff_half = compare_pair(cand, ref_half, ordered_t[i], ordered_t[i + 1], expected_ratio=2.0, gates=gates)
        diff_quarter = compare_pair(cand, ref_quarter, ordered_t[i], ordered_t[i + 2], expected_ratio=4.0, gates=gates)

        mid_ratio = ref_half.dt_ms / ref_quarter.dt_ms if ref_quarter.dt_ms > 0.0 else float("inf")
        mid_ratio_ok = abs(mid_ratio - 2.0) <= gates["halving_ratio_tol"]
        if not mid_ratio_ok:
            reject_reasons.append(f"ref_halving_mismatch: {ref_half.dt_ms}/{ref_quarter.dt_ms}={mid_ratio:.6f}")
        if diff_half.reject_reason:
            reject_reasons.append(f"vs_h2:{diff_half.reject_reason}")
        if diff_quarter.reject_reason:
            reject_reasons.append(f"vs_h4:{diff_quarter.reject_reason}")

        pass_both = mid_ratio_ok and diff_half.pass_all and diff_quarter.pass_all and cand.is_valid()
        results.append(
            GateComparison(
                case_id=cand.case_id,
                integrator=cand.integrator,
                dt_ms=cand.dt_ms,
                candidate_valid=cand.is_valid(),
                has_both_refs=True,
                pass_both_refs=pass_both,
                reject_reasons=reject_reasons,
                vs_half=diff_half,
                vs_quarter=diff_quarter,
            )
        )
    return results
