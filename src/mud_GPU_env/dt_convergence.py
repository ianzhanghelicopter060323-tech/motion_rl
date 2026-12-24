"""M3 Stage 1: Automatic physics-dt convergence analyzer and integrity validator.

Reads existing M2 Stage-B NPZ series (`diag_<mode>_dt<X>ms.npz`) and/or newly collected
finer-dt NPZ series, strictly validates:
  - 1D array shapes & scalar dt_s, finiteness, exact full step count `round(duration / dt)`,
    control_dt (20 ms) exact divisibility, per-step timestamp match `(i+1)*dt` within 1 us,
    and just-touching zero initial state (`F[0]==0`, `sink[0]<=1e-5 m`).
  - Homogeneous run metadata across all compared series: identical `(viscous_mode, mud_dtype,
    water_content_pct, solver_pos_iters, solver_vel_iters)` (rejects mixing different
    constitutive modes, dtypes, water contents, or solver settings).
  - Strictly successive halving for the two finer reference steps: `dt_i / dt_{i+1} == 2`
    and `dt_{i+1} / dt_{i+2} == 2`.
  - Fixed M3 engineering thresholds against BOTH consecutive halved references:
      * max sinkage difference <= 1.0 mm
      * total vertical impulse relative difference <= 2.0%
      * peak vertical force relative difference <= 5.0%
      * final pelvis height difference <= 2.0 mm
      * last-0.20 s (exact `round(0.20/dt)` samples) vertical force std <= 40.0 N
        for candidate AND both finer references.
  - Full-trajectory alignment honoring sampling timing:
      * `F_mud_z_total_N` and `max_sinkage_m` aligned on step-start times `k * dt`
      * `pelvis_z_rel_m` aligned on step-end times `(k + 1) * dt`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Fixed M3 Stage 1 engineering convergence thresholds (do not relax post hoc)
THRESHOLDS: Dict[str, float] = {
    "max_sinkage_diff_mm": 1.0,
    "max_impulse_rel_diff": 0.02,
    "max_peak_rel_diff": 0.05,
    "max_final_pelvis_z_diff_mm": 2.0,
    "max_last_0p2s_std_N": 40.0,
}

CONTROL_DT_S = 0.020

REQUIRED_NPZ_KEYS = (
    "time_s",
    "dt_s",
    "F_mud_z_total_N",
    "max_sinkage_m",
    "pelvis_z_rel_m",
)


@dataclass(frozen=True)
class SeriesConfigSignature:
    viscous_mode: str
    mud_dtype: str
    water_content_pct: int
    solver_pos_iters: Optional[int]
    solver_vel_iters: Optional[int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "viscous_mode": self.viscous_mode,
            "mud_dtype": self.mud_dtype,
            "water_content_pct": self.water_content_pct,
            "solver_pos_iters": self.solver_pos_iters,
            "solver_vel_iters": self.solver_vel_iters,
        }


@dataclass
class DtSeries:
    path: Path
    label: str
    config: SeriesConfigSignature
    dt_s: float
    time_s: np.ndarray
    F_mud_z_N: np.ndarray
    max_sinkage_m: np.ndarray
    pelvis_z_rel_m: np.ndarray
    num_steps: int
    duration_s: float
    peak_F_N: float
    min_F_N: float
    impulse_Ns: float
    max_sinkage_mm: float
    final_pelvis_z_m: float
    last_0p2s_std_N: float
    last_0p2s_sample_count: int
    first_frame_F_N: float
    first_frame_sinkage_mm: float
    time_max_abs_err_s: float


def _read_optional_meta_scalar(data: Any, key: str) -> Optional[Any]:
    if key not in data:
        return None
    val = data[key]
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            item = val.item()
        elif val.size == 1:
            item = val.reshape(-1)[0].item()
        else:
            raise ValueError(f"Metadata key {key!r} must be scalar, got shape {val.shape}")
    else:
        item = val
    if isinstance(item, bytes):
        item = item.decode("utf-8")
    if item == "None" or item == "":
        return None
    return item


def _infer_config_signature(npz_path: Path, data: Any) -> SeriesConfigSignature:
    """Read explicit NPZ metadata or infer legacy M2 naming signature (never silently mix unknown)."""
    v_mode = _read_optional_meta_scalar(data, "meta_viscous_mode")
    m_dtype = _read_optional_meta_scalar(data, "meta_mud_dtype")
    wc = _read_optional_meta_scalar(data, "meta_water_content_pct")
    s_pos = _read_optional_meta_scalar(data, "meta_solver_pos_iters")
    s_vel = _read_optional_meta_scalar(data, "meta_solver_vel_iters")

    stem = npz_path.stem
    if v_mode is None:
        if "raw_d4a" in stem:
            v_mode = "raw_d4a"
        elif "implicit_06kg" in stem:
            v_mode = "implicit_06kg"
        else:
            raise ValueError(
                f"Cannot determine viscous_mode for {npz_path} (missing meta_viscous_mode and filename tag)"
            )
    if m_dtype is None:
        if "float64" in stem:
            m_dtype = "float64"
        elif "float32" in stem:
            m_dtype = "float32"
        else:
            # Legacy M2 NPZ files ran in float32
            m_dtype = "float32"
    if wc is None:
        m = re.search(r"W(25|35|45)", stem)
        wc = int(m.group(1)) if m else 25
    else:
        wc = int(wc)

    pos_i = None if s_pos is None or int(s_pos) < 0 else int(s_pos)
    vel_i = None if s_vel is None or int(s_vel) < 0 else int(s_vel)
    return SeriesConfigSignature(
        viscous_mode=str(v_mode),
        mud_dtype=str(m_dtype),
        water_content_pct=wc,
        solver_pos_iters=pos_i,
        solver_vel_iters=vel_i,
    )


def load_and_validate_dt_npz(
    npz_path: Path,
    expected_duration_s: float = 0.40,
    control_dt_s: float = CONTROL_DT_S,
    max_init_sinkage_m: float = 1e-5,
    max_init_force_N: float = 1e-3,
    label: Optional[str] = None,
) -> DtSeries:
    """Load an M2/M3 diag NPZ and strictly verify integrity, shapes, step count, and timing."""
    p = Path(npz_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"NPZ file not found: {p}")

    data = np.load(p, allow_pickle=False)
    missing = [k for k in REQUIRED_NPZ_KEYS if k not in data]
    if missing:
        raise ValueError(f"NPZ {p} missing required keys: {missing}")

    # Strict scalar dt_s check (0D scalar only)
    dt_raw = np.asarray(data["dt_s"], dtype=np.float64)
    if dt_raw.ndim != 0:
        raise ValueError(f"NPZ {p} dt_s must be a 0D scalar, got shape {dt_raw.shape}")
    dt_s = float(dt_raw.item())
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError(f"NPZ {p} has invalid dt_s={dt_s}")

    # Strict control_dt divisibility check
    decim = int(round(control_dt_s / dt_s))
    if decim < 1 or abs(decim * dt_s - control_dt_s) > 1e-9:
        raise ValueError(f"NPZ {p} dt_s={dt_s} does not evenly divide control_dt_s={control_dt_s}")

    # Strict 1D array shape checks (no silent reshape of 2D arrays)
    arrays: Dict[str, np.ndarray] = {}
    for key in ("time_s", "F_mud_z_total_N", "max_sinkage_m", "pelvis_z_rel_m"):
        arr = np.asarray(data[key], dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"NPZ {p} field {key!r} must be 1D, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            bad_idx = int(np.where(~np.isfinite(arr))[0][0])
            raise ValueError(f"NPZ {p} contains non-finite value in {key} at index {bad_idx}")
        arrays[key] = arr

    time_s = arrays["time_s"]
    fz = arrays["F_mud_z_total_N"]
    sink = arrays["max_sinkage_m"]
    pz = arrays["pelvis_z_rel_m"]

    expected_steps = int(round(expected_duration_s / dt_s))
    if abs(expected_steps * dt_s - expected_duration_s) > 1e-9:
        raise ValueError(f"NPZ {p} expected_duration_s={expected_duration_s} is not a multiple of dt_s={dt_s}")

    n = len(time_s)
    if not (len(fz) == len(sink) == len(pz) == n):
        raise ValueError(f"NPZ {p} length mismatch: time={n}, F={len(fz)}, sink={len(sink)}, pz={len(pz)}")
    if n != expected_steps:
        raise ValueError(
            f"NPZ {p} incomplete/extra sample count: got {n}, expected exact {expected_steps} "
            f"for duration={expected_duration_s}s and dt={dt_s}s"
        )

    # Strict per-step timestamp check against (i + 1) * dt_s (allowing 1e-6 s rounding from M2 6-decimal save)
    expected_times = np.arange(1, expected_steps + 1, dtype=np.float64) * dt_s
    time_err = float(np.max(np.abs(time_s - expected_times)))
    if time_err > 1e-6 + 1e-12:
        raise ValueError(
            f"NPZ {p} time_s deviates from (i+1)*dt_s by {time_err:.3e} s (> 1e-6 s tolerance)"
        )

    if abs(float(fz[0])) > max_init_force_N or float(sink[0]) > max_init_sinkage_m:
        raise ValueError(
            f"NPZ {p} violates just-touching zero initial state: F[0]={fz[0]:.4f} N, sink[0]={sink[0]*1e3:.4f} mm"
        )

    # Exact last 0.20 s sample count
    n_tail = int(round(0.20 / dt_s))
    if n_tail < 1 or n_tail > n or abs(n_tail * dt_s - 0.20) > 1e-9:
        raise ValueError(f"NPZ {p} cannot extract exact last 0.20 s window with dt_s={dt_s}")

    cfg_sig = _infer_config_signature(p, data)

    return DtSeries(
        path=p,
        label=label or p.stem,
        config=cfg_sig,
        dt_s=dt_s,
        time_s=time_s,
        F_mud_z_N=fz,
        max_sinkage_m=sink,
        pelvis_z_rel_m=pz,
        num_steps=n,
        duration_s=float(expected_times[-1]),
        peak_F_N=float(np.max(fz)),
        min_F_N=float(np.min(fz)),
        impulse_Ns=float(np.sum(fz) * dt_s),
        max_sinkage_mm=float(np.max(sink) * 1000.0),
        final_pelvis_z_m=float(pz[-1]),
        last_0p2s_std_N=float(np.std(fz[-n_tail:])),
        last_0p2s_sample_count=n_tail,
        first_frame_F_N=float(fz[0]),
        first_frame_sinkage_mm=float(sink[0] * 1000.0),
        time_max_abs_err_s=time_err,
    )


def compare_pair_trajectories(cand: DtSeries, ref: DtSeries) -> Dict[str, Any]:
    """Compare candidate series against a finer reference series on scalar gates & full trajectory.

    Full-trajectory alignment:
      - `F_mud_z_total_N` and `max_sinkage_m` are sampled at step start `k * dt`.
      - `pelvis_z_rel_m` is sampled at step end `(k + 1) * dt`.
    """
    if ref.dt_s >= cand.dt_s:
        raise ValueError(f"Reference dt ({ref.dt_s}) must be strictly finer than candidate dt ({cand.dt_s})")

    sinkage_diff_mm = abs(cand.max_sinkage_mm - ref.max_sinkage_mm)
    impulse_rel_diff = abs(cand.impulse_Ns - ref.impulse_Ns) / max(abs(ref.impulse_Ns), 1e-12)
    peak_rel_diff = abs(cand.peak_F_N - ref.peak_F_N) / max(abs(ref.peak_F_N), 1e-12)
    final_pelvis_z_diff_mm = abs(cand.final_pelvis_z_m - ref.final_pelvis_z_m) * 1000.0

    # Step-start timestamps for pre-step mud force & sinkage; step-end timestamps for post-step pelvis z
    t_start_c = np.arange(cand.num_steps, dtype=np.float64) * cand.dt_s
    t_start_r = np.arange(ref.num_steps, dtype=np.float64) * ref.dt_s
    t_end_c = np.arange(1, cand.num_steps + 1, dtype=np.float64) * cand.dt_s
    t_end_r = np.arange(1, ref.num_steps + 1, dtype=np.float64) * ref.dt_s

    ref_fz_on_c = np.interp(t_start_c, t_start_r, ref.F_mud_z_N)
    ref_sk_on_c = np.interp(t_start_c, t_start_r, ref.max_sinkage_m)
    ref_pz_on_c = np.interp(t_end_c, t_end_r, ref.pelvis_z_rel_m)

    fz_diff = cand.F_mud_z_N - ref_fz_on_c
    sk_diff_mm = (cand.max_sinkage_m - ref_sk_on_c) * 1000.0
    pz_diff_mm = (cand.pelvis_z_rel_m - ref_pz_on_c) * 1000.0

    gate_checks = {
        "sinkage_diff_le_1mm": sinkage_diff_mm <= THRESHOLDS["max_sinkage_diff_mm"],
        "impulse_rel_le_2pct": impulse_rel_diff <= THRESHOLDS["max_impulse_rel_diff"],
        "peak_rel_le_5pct": peak_rel_diff <= THRESHOLDS["max_peak_rel_diff"],
        "final_pelvis_z_diff_le_2mm": final_pelvis_z_diff_mm <= THRESHOLDS["max_final_pelvis_z_diff_mm"],
        "candidate_last_0p2s_std_le_40N": cand.last_0p2s_std_N <= THRESHOLDS["max_last_0p2s_std_N"],
        "reference_last_0p2s_std_le_40N": ref.last_0p2s_std_N <= THRESHOLDS["max_last_0p2s_std_N"],
    }
    failed_gates = [k for k, v in gate_checks.items() if not v]

    return {
        "candidate_dt_ms": round(cand.dt_s * 1000.0, 6),
        "reference_dt_ms": round(ref.dt_s * 1000.0, 6),
        "passed": len(failed_gates) == 0,
        "failed_gates": failed_gates,
        "scalar_diffs": {
            "max_sinkage_diff_mm": round(sinkage_diff_mm, 6),
            "impulse_rel_diff": round(impulse_rel_diff, 6),
            "peak_rel_diff": round(peak_rel_diff, 6),
            "final_pelvis_z_diff_mm": round(final_pelvis_z_diff_mm, 6),
            "candidate_last_0p2s_std_N": round(cand.last_0p2s_std_N, 4),
            "reference_last_0p2s_std_N": round(ref.last_0p2s_std_N, 4),
        },
        "full_trajectory_diffs": {
            "alignment_note": "F_mud_z & max_sinkage aligned on step-start k*dt; pelvis_z aligned on step-end (k+1)*dt",
            "F_mud_z_rms_N": round(float(np.sqrt(np.mean(fz_diff ** 2))), 4),
            "F_mud_z_max_abs_N": round(float(np.max(np.abs(fz_diff))), 4),
            "sinkage_rms_mm": round(float(np.sqrt(np.mean(sk_diff_mm ** 2))), 4),
            "sinkage_max_abs_mm": round(float(np.max(np.abs(sk_diff_mm))), 4),
            "pelvis_z_rms_mm": round(float(np.sqrt(np.mean(pz_diff_mm ** 2))), 4),
            "pelvis_z_max_abs_mm": round(float(np.max(np.abs(pz_diff_mm))), 4),
        },
    }


def _estimate_richardson(s0: DtSeries, s1: DtSeries, s2: DtSeries) -> Dict[str, Any]:
    """Estimate empirical convergence order p and extrapolated limit for max_sinkage_mm."""
    d01 = s1.max_sinkage_mm - s0.max_sinkage_mm
    d12 = s2.max_sinkage_mm - s1.max_sinkage_mm
    r_dt = s0.dt_s / s1.dt_s
    monotone = (d01 * d12) > 0.0
    p_est: Optional[float] = None
    extrap_mm: Optional[float] = None
    if monotone and abs(d12) > 1e-9 and abs(d01) > abs(d12) and r_dt > 1.0:
        p_est = math.log(abs(d01 / d12)) / math.log(r_dt)
        denom = (r_dt ** p_est) - 1.0
        if denom > 1e-9:
            extrap_mm = s2.max_sinkage_mm + d12 / denom
    return {
        "triplet_dt_ms": [round(s.dt_s * 1000.0, 6) for s in (s0, s1, s2)],
        "sinkage_mm": [round(s.max_sinkage_mm, 4) for s in (s0, s1, s2)],
        "delta_01_mm": round(d01, 4),
        "delta_12_mm": round(d12, 4),
        "monotone_shrinking": bool(monotone and abs(d12) < abs(d01)),
        "empirical_order_p": round(p_est, 4) if p_est is not None else None,
        "richardson_extrap_limit_mm": round(extrap_mm, 4) if extrap_mm is not None else None,
    }


def evaluate_dt_convergence(
    npz_paths: Sequence[Path],
    expected_duration_s: float = 0.40,
) -> Dict[str, Any]:
    """Validate all NPZ files, enforce homogeneous config, and evaluate 2-consecutive-halved convergence."""
    if not npz_paths:
        raise ValueError("No NPZ files provided")

    series_list = [load_and_validate_dt_npz(p, expected_duration_s=expected_duration_s) for p in npz_paths]

    # Reject mixing different constitutive mode, dtype, water content, or solver configs
    base_cfg = series_list[0].config
    for s in series_list[1:]:
        if s.config != base_cfg:
            raise ValueError(
                f"Mixed configuration rejected: {s.path} has {s.config.to_dict()} != {base_cfg.to_dict()}"
            )

    # Sort strictly coarse -> fine (largest dt first)
    series_list.sort(key=lambda s: s.dt_s, reverse=True)

    # Reject duplicate dt values
    for i in range(len(series_list) - 1):
        if abs(series_list[i].dt_s - series_list[i + 1].dt_s) <= 1e-9:
            raise ValueError(
                f"Duplicate dt_s={series_list[i].dt_s} found in {series_list[i].path} and {series_list[i+1].path}"
            )

    summary_rows = [
        {
            "label": s.label,
            "path": str(s.path),
            "dt_ms": round(s.dt_s * 1000.0, 6),
            "num_steps": s.num_steps,
            "duration_s": round(s.duration_s, 6),
            "peak_F_N": round(s.peak_F_N, 4),
            "min_F_N": round(s.min_F_N, 4),
            "impulse_Ns": round(s.impulse_Ns, 6),
            "max_sinkage_mm": round(s.max_sinkage_mm, 4),
            "final_pelvis_z_m": round(s.final_pelvis_z_m, 6),
            "last_0p2s_std_N": round(s.last_0p2s_std_N, 4),
            "last_0p2s_sample_count": s.last_0p2s_sample_count,
            "time_max_abs_err_s": round(s.time_max_abs_err_s, 8),
        }
        for s in series_list
    ]

    candidate_evals: List[Dict[str, Any]] = []
    converged_candidates: List[float] = []

    for i, cand in enumerate(series_list):
        if i + 2 >= len(series_list):
            candidate_evals.append({
                "candidate_dt_ms": round(cand.dt_s * 1000.0, 6),
                "evaluable": False,
                "converged": False,
                "reason": "Fewer than 2 finer reference timesteps available",
            })
            continue

        ref1 = series_list[i + 1]
        ref2 = series_list[i + 2]
        ratio_1 = cand.dt_s / ref1.dt_s
        ratio_2 = ref1.dt_s / ref2.dt_s
        if abs(ratio_1 - 2.0) > 1e-6 or abs(ratio_2 - 2.0) > 1e-6:
            candidate_evals.append({
                "candidate_dt_ms": round(cand.dt_s * 1000.0, 6),
                "evaluable": False,
                "converged": False,
                "reason": (
                    f"Next two finer refs are not strictly successive halvings: "
                    f"ratios={ratio_1:.4f}, {ratio_2:.4f} (expected 2.0, 2.0)"
                ),
            })
            continue

        cmp1 = compare_pair_trajectories(cand, ref1)
        cmp2 = compare_pair_trajectories(cand, ref2)
        rich = _estimate_richardson(cand, ref1, ref2)
        ok = bool(cmp1["passed"] and cmp2["passed"])
        if ok:
            converged_candidates.append(round(cand.dt_s * 1000.0, 6))

        candidate_evals.append({
            "candidate_dt_ms": round(cand.dt_s * 1000.0, 6),
            "evaluable": True,
            "converged": ok,
            "vs_finer_1": cmp1,
            "vs_finer_2": cmp2,
            "richardson": rich,
            "failed_reasons": sorted(set(cmp1["failed_gates"] + cmp2["failed_gates"])),
        })

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config_signature": base_cfg.to_dict(),
        "thresholds": THRESHOLDS,
        "num_series": len(series_list),
        "series_summary": summary_rows,
        "candidate_evaluations": candidate_evals,
        "converged_candidates_ms": converged_candidates,
        "overall_converged": len(converged_candidates) > 0,
        "recommended_dt_ms": converged_candidates[0] if converged_candidates else None,
    }


def render_convergence_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# M3 Stage 1 Physics Timestep Convergence Report",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Config Signature**: `{report['config_signature']}`",
        f"- **Overall Converged (2 consecutive halved refs)**: `{report['overall_converged']}`",
        f"- **Recommended Coarsest Converged dt (ms)**: `{report['recommended_dt_ms']}`",
        "",
        "## Fixed Engineering Thresholds",
        "",
        f"- Max sinkage diff <= `{THRESHOLDS['max_sinkage_diff_mm']} mm`",
        f"- Impulse rel diff <= `{THRESHOLDS['max_impulse_rel_diff'] * 100:.1f}%`",
        f"- Peak force rel diff <= `{THRESHOLDS['max_peak_rel_diff'] * 100:.1f}%`",
        f"- Final pelvis z diff <= `{THRESHOLDS['max_final_pelvis_z_diff_mm']} mm`",
        f"- Last-0.20 s (exact `0.20/dt` samples) Fz std <= `{THRESHOLDS['max_last_0p2s_std_N']} N` (candidate & both refs)",
        "",
        "## Series Summary (Coarse -> Fine)",
        "",
        "| dt (ms) | Steps | Peak Fz (N) | Min Fz (N) | Impulse (N·s) | Max Sinkage (mm) | Final Pelvis z (m) | Last-0.2s Std (N) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["series_summary"]:
        lines.append(
            f"| {r['dt_ms']:g} | {r['num_steps']} | {r['peak_F_N']:.2f} | {r['min_F_N']:.2f} | "
            f"{r['impulse_Ns']:.4f} | {r['max_sinkage_mm']:.3f} | {r['final_pelvis_z_m']:.5f} | {r['last_0p2s_std_N']:.2f} |"
        )

    lines.extend(["", "## Candidate Convergence Evaluations (vs 2 Consecutive Halved Refs)", ""])
    lines.append("| Candidate dt (ms) | Evaluable | Converged | vs Finer-1 (Δsink mm / Δimp% / Δpeak% / Δpz mm) | vs Finer-2 (Δsink mm / Δimp% / Δpeak% / Δpz mm) | Failed Gates |")
    lines.append("|---:|---:|---:|---|---|---|")
    for ev in report["candidate_evaluations"]:
        if not ev["evaluable"]:
            lines.append(f"| {ev['candidate_dt_ms']:g} | False | False | - | - | `{ev['reason']}` |")
            continue
        c1 = ev["vs_finer_1"]["scalar_diffs"]
        c2 = ev["vs_finer_2"]["scalar_diffs"]
        s1 = f"{ev['vs_finer_1']['reference_dt_ms']:g}ms: {c1['max_sinkage_diff_mm']:.3f} / {c1['impulse_rel_diff']*100:.2f}% / {c1['peak_rel_diff']*100:.2f}% / {c1['final_pelvis_z_diff_mm']:.3f}"
        s2 = f"{ev['vs_finer_2']['reference_dt_ms']:g}ms: {c2['max_sinkage_diff_mm']:.3f} / {c2['impulse_rel_diff']*100:.2f}% / {c2['peak_rel_diff']*100:.2f}% / {c2['final_pelvis_z_diff_mm']:.3f}"
        lines.append(f"| {ev['candidate_dt_ms']:g} | True | {ev['converged']} | {s1} | {s2} | `{ev['failed_reasons']}` |")
    return "\n".join(lines) + "\n"
