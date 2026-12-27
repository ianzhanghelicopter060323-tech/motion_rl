"""Experiment A: Prescribed continuous analytic trajectory on W25 raw D4-A.

Measures vertical force, peak force, negative impulse, and net impulse across
dt in {5, 2.5, 1.25, 0.625, 0.3125, 0.15625, 0.078125} ms using identical
sampling phase (exact t_k = k * h, k = 0..N, initialized at t=0 without a spurious
pre-step).

Motions (duration T = 0.40 s, 4x2 = 8 patches matching G1SoleGeometry):
  - a_flat: level sole moving smoothly from 5 mm clearance down to 35 mm nominal
    penetration and back to 5 mm clearance.
  - a_pitch: same sole-center vertical motion plus smooth pitch 0 -> 8 deg (toe down) -> 0 deg
    about sole center (x_c, 0, z_sole), with exact rigid-body patch velocity
    u_i = z_dot + (dd_i / dtheta) * theta_dot.

Uses frozen Mud Model V1.0 `ScalarMudChannel` (raw D4-A, NO 0.6 kg approximation).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from mud_GPU_env.params import G1SoleGeometry, MudConstitutiveParams, TABLE_S1_VERTICAL, UnresolvedAssumptions
from mud_CPU_env.metrics import (
    DEFAULT_DT_MS,
    RunMetrics,
    count_oscillation_reversals,
    evaluate_dt_sweep,
    piecewise_linear_abs_integral,
    piecewise_linear_negative_integral,
    trapz_integral,
)

# Import frozen ScalarMudChannel without modifying it
import sys
from pathlib import Path

_MUD_CPU_TEST_DIR = str(Path(__file__).resolve().parent.parent / "muddy_model_CPU_test")
if _MUD_CPU_TEST_DIR not in sys.path:
    sys.path.insert(0, _MUD_CPU_TEST_DIR)

from core import ScalarMudChannel  # type: ignore  # noqa: E402


def sole_patch_offsets_center(sole: G1SoleGeometry = G1SoleGeometry()) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return 4x2 patch offsets (dx_i, dy_i) relative to sole geometric center (x_c, 0) and patch area dA.

    Order matches `meshgrid(xc, yc, indexing='ij')` in `BatchedDualFootMudModel`.
    """
    x_c = 0.5 * (sole.x_min + sole.x_max)
    xs = np.linspace(sole.x_min, sole.x_max, 5, dtype=np.float64)
    ys = np.linspace(-sole.y_half, sole.y_half, 3, dtype=np.float64)
    xc = 0.5 * (xs[:-1] + xs[1:]) - x_c
    yc = 0.5 * (ys[:-1] + ys[1:])
    XX, YY = np.meshgrid(xc, yc, indexing="ij")
    dxs = XX.reshape(-1)
    dys = YY.reshape(-1)
    dA = float(sole.flat_area) / 8.0
    return dxs, dys, dA


def analytic_motion_a(
    t: float,
    duration_s: float,
    max_pitch_deg: float,
    clearance_m: float = 0.005,
    stroke_m: float = 0.040,
) -> Tuple[float, float, float, float]:
    """Smooth C-infinity raised-cosine push-down and pull-out motion.

    Returns (z_c, z_dot, theta_rad, theta_dot_rad_s):
      - z_c: downward depth of sole center below mud surface z=0 [m]
             (-clearance_m at t=0,T; +(stroke_m - clearance_m) at t=T/2)
      - theta_rad: pitch (+ = toe down) [rad]
    """
    w = 2.0 * math.pi / duration_s
    g = 0.5 * (1.0 - math.cos(w * t))
    dg = 0.5 * w * math.sin(w * t)
    z_c = -clearance_m + stroke_m * g
    z_dot = stroke_m * dg
    amp_rad = math.radians(max_pitch_deg)
    theta = amp_rad * g
    theta_dot = amp_rad * dg
    return z_c, z_dot, theta, theta_dot


def patch_depths_and_vels(
    z_c: float,
    z_dot: float,
    theta: float,
    theta_dot: float,
    phi: float,
    phi_dot: float,
    dxs: np.ndarray,
    dys: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact rigid-body patch signed depth d_raw (downward +) and downward velocity u.

    Matching R = R_y(theta) @ R_x(phi):
      d_raw_i = z_c + sin(theta) * dx_i - cos(theta) * sin(phi) * dy_i
      dd_i / dtheta = cos(theta) * dx_i + sin(theta) * sin(phi) * dy_i
      dd_i / dphi   = -cos(theta) * cos(phi) * dy_i
      u_i = z_dot + (dd_i/dtheta)*theta_dot + (dd_i/dphi)*phi_dot
    """
    st, ct = math.sin(theta), math.cos(theta)
    sp, cp = math.sin(phi), math.cos(phi)
    d_raw = z_c + st * dxs - ct * sp * dys
    dd_dth = ct * dxs + st * sp * dys
    dd_dph = -ct * cp * dys
    u = z_dot + dd_dth * theta_dot + dd_dph * phi_dot
    return d_raw, u, dd_dth, dd_dph


def run_exp_a_single(
    dt_ms: float,
    motion: str = "flat",
    duration_s: float = 0.40,
    params: MudConstitutiveParams = TABLE_S1_VERTICAL[25],
    assumptions: UnresolvedAssumptions = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02),
    sole: G1SoleGeometry = G1SoleGeometry(),
) -> Tuple[RunMetrics, Dict[str, np.ndarray]]:
    """Run a single dt for Experiment A (flat or pitch) with exact common-phase sampling."""
    if motion not in ("flat", "pitch"):
        raise ValueError(f"Unknown motion {motion!r}; expected 'flat' or 'pitch'")
    max_pitch_deg = 0.0 if motion == "flat" else 8.0
    case_id = f"a_{motion}"

    dt_s = dt_ms * 1e-3
    n_steps = int(round(duration_s / dt_s))
    if abs(n_steps * dt_s - duration_s) > 1e-12:
        raise ValueError(f"duration_s={duration_s} is not an exact multiple of dt_s={dt_s}")

    dxs, dys, dA = sole_patch_offsets_center(sole)
    n_p = len(dxs)
    channels = [ScalarMudChannel(params, assumptions, sigma_Y_mode="table") for _ in range(n_p)]

    ts = np.arange(n_steps + 1, dtype=np.float64) * dt_s
    z_cs = np.empty(n_steps + 1, dtype=np.float64)
    z_deeps = np.empty(n_steps + 1, dtype=np.float64)
    z_dots = np.empty(n_steps + 1, dtype=np.float64)
    thetas = np.empty(n_steps + 1, dtype=np.float64)
    F_mud_z = np.empty(n_steps + 1, dtype=np.float64)
    F_suction_z = np.empty(n_steps + 1, dtype=np.float64)
    tau_pitch = np.empty(n_steps + 1, dtype=np.float64)

    # Initial state at t = 0 (strictly airborne at 5 mm clearance, no spurious pre-step)
    zc0, zd0, th0, thd0 = analytic_motion_a(0.0, duration_s, max_pitch_deg)
    d0_raw, u0, _, _ = patch_depths_and_vels(zc0, zd0, th0, thd0, 0.0, 0.0, dxs, dys)
    d_prev = np.maximum(0.0, d0_raw)
    u_prev = u0

    z_cs[0] = zc0
    z_deeps[0] = float(np.max(d_prev))
    z_dots[0] = zd0
    thetas[0] = th0
    F_mud_z[0] = 0.0
    F_suction_z[0] = 0.0
    tau_pitch[0] = 0.0

    for k in range(n_steps):
        t_mid = (k + 0.5) * dt_s
        t1 = (k + 1) * dt_s

        zcm, zdm, thm, thdm = analytic_motion_a(t_mid, duration_s, max_pitch_deg)
        dm_raw, um, _, _ = patch_depths_and_vels(zcm, zdm, thm, thdm, 0.0, 0.0, dxs, dys)

        zc1, zd1, th1, thd1 = analytic_motion_a(t1, duration_s, max_pitch_deg)
        d1_raw, u1, dd_dth1, _ = patch_depths_and_vels(zc1, zd1, th1, thd1, 0.0, 0.0, dxs, dys)

        f_patches = np.zeros(n_p, dtype=np.float64)
        f_suc_patches = np.zeros(n_p, dtype=np.float64)
        for i in range(n_p):
            # Pass exact signed depths d0_raw, d1_raw so ScalarMudChannel linear crossing split works accurately
            out, _ = channels[i].step(
                float(d0_raw[i]),
                float(u_prev[i]),
                float(d1_raw[i]),
                float(u1[i]),
                dt_s,
                d_mid=float(dm_raw[i]),
                u_mid=float(um[i]),
                release_on_zero=True,
            )
            if out.in_contact and d1_raw[i] > 0.0:
                f_patches[i] = dA * out.sigma_tot
                f_suc_patches[i] = dA * out.sigma_s_gated

        z_cs[k + 1] = zc1
        z_deeps[k + 1] = float(np.max(np.maximum(0.0, d1_raw)))
        z_dots[k + 1] = zd1
        thetas[k + 1] = th1
        F_mud_z[k + 1] = float(np.sum(f_patches))
        F_suction_z[k + 1] = float(np.sum(f_suc_patches))
        tau_pitch[k + 1] = float(-np.sum(f_patches * dd_dth1))

        d0_raw = d1_raw
        u_prev = u1

    is_finite = bool(np.all(np.isfinite(F_mud_z)) and np.all(np.isfinite(z_deeps)))
    anomalies: List[str] = []
    if not is_finite:
        anomalies.append("non_finite_output")

    metrics = RunMetrics(
        case_id=case_id,
        integrator="prescribed_raw_d4a",
        dt_ms=dt_ms,
        dt_s=dt_s,
        duration_s=duration_s,
        n_steps=n_steps,
        is_finite=is_finite,
        diverged=not is_finite,
        anomaly_flags=anomalies,
        max_sinkage_mm=float(np.max(z_deeps) * 1000.0) if is_finite else float("nan"),
        max_center_sinkage_mm=float(np.max(z_cs) * 1000.0) if is_finite else float("nan"),
        final_sinkage_mm=float(z_deeps[-1] * 1000.0) if is_finite else float("nan"),
        peak_force_N=float(np.max(F_mud_z)) if is_finite else float("nan"),
        min_force_N=float(np.min(F_mud_z)) if is_finite else float("nan"),
        net_impulse_Ns=trapz_integral(ts, F_mud_z) if is_finite else float("nan"),
        neg_impulse_Ns=piecewise_linear_negative_integral(ts, F_mud_z) if is_finite else float("nan"),
        total_abs_impulse_Ns=piecewise_linear_abs_integral(ts, F_mud_z) if is_finite else float("nan"),
        max_abs_pitch_deg=float(np.rad2deg(np.max(np.abs(thetas)))) if is_finite else float("nan"),
        max_abs_roll_deg=0.0,
        final_pitch_deg=float(np.rad2deg(thetas[-1])) if is_finite else float("nan"),
        final_roll_deg=0.0,
        max_abs_tau_pitch_Nm=float(np.max(np.abs(tau_pitch))) if is_finite else float("nan"),
        max_abs_tau_roll_Nm=0.0,
        vel_reversal_count=count_oscillation_reversals(z_dots),
        force_reversal_count=count_oscillation_reversals(F_mud_z),
    )
    traces = {
        "t_s": ts,
        "z_c_m": z_cs,
        "z_deep_m": z_deeps,
        "z_dot_mps": z_dots,
        "theta_rad": thetas,
        "F_mud_z_N": F_mud_z,
        "F_suction_z_N": F_suction_z,
        "tau_pitch_Nm": tau_pitch,
    }
    return metrics, traces


def run_exp_a_suite(
    dt_ms_list: Sequence[float] = DEFAULT_DT_MS,
    duration_s: float = 0.40,
) -> Dict[str, Any]:
    """Run Experiment A (flat + pitch) across all dt levels and evaluate gates."""
    out: Dict[str, Any] = {}
    for motion in ("flat", "pitch"):
        metrics_list: List[RunMetrics] = []
        traces_list: List[Dict[str, np.ndarray]] = []
        for dt_ms in dt_ms_list:
            m, tr = run_exp_a_single(dt_ms=dt_ms, motion=motion, duration_s=duration_s)
            metrics_list.append(m)
            traces_list.append(tr)
        gates = evaluate_dt_sweep(metrics_list, traces_list)
        out[f"a_{motion}"] = {
            "metrics": metrics_list,
            "traces": traces_list,
            "gates": gates,
        }
    return out
