"""Experiment B: 1-DOF vertical mass block on W25 raw D4-A mud.

Time layering & discrete momentum closure:
  - Nodal arrays (length N+1, timestamps t_s[k] = k*h):
      z_m, u_mps, F_mud_z_node_N (post-step constitutive evaluation at (z_k, u_k), reference only).
  - Step-applied arrays (length N, interval [k*h, (k+1)*h], timestamps t_step_mid_s[k] = (k+0.5)*h):
      * F_load_mid_N[k]         = F_load((k+0.5)*h) (gravity counted ONCE inside F_load)
      * F_mud_z_step_applied_N[k]: actual mud force applied by the solver during step k,
        computed directly from constitutive terms (NEVER back-solved from m*(u1-u)/h):
          - explicit_viscous:      F_nonvisc_k + c_mud_k * u_k
          - semi_implicit_viscous: F_nonvisc_k + c_mud_k * u_{k+1}
      * step_lin_mom_res_Ns[k]  = m*(u_{k+1} - u_k) - h*(F_load_mid_N[k] - F_mud_z_step_applied_N[k])
  - Primary peak force, net impulse, and negative impulse gates use F_mud_z_step_applied_N.
  - Nodal constitutive peak/impulses are retained separately as reference only.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mud_GPU_env.params import G1SoleGeometry, MudConstitutiveParams, TABLE_S1_VERTICAL, UnresolvedAssumptions
from mud_CPU_env.metrics import (
    DEFAULT_DT_MS,
    RunMetrics,
    count_oscillation_reversals,
    evaluate_dt_sweep,
    piecewise_linear_negative_integral,
    trapz_integral,
)

_MUD_CPU_TEST_DIR = str(Path(__file__).resolve().parent.parent / "muddy_model_CPU_test")
if _MUD_CPU_TEST_DIR not in sys.path:
    sys.path.insert(0, _MUD_CPU_TEST_DIR)

from core import ScalarMudChannel, gate_H  # type: ignore  # noqa: E402


@dataclass(frozen=True)
class ExpBConfig:
    case_id: str
    mass_kg: float
    mass_role: str
    peak_load_N: float
    pull_load_N: float = -40.0
    push_end_s: float = 0.30
    duration_s: float = 0.40
    z_init_m: float = 0.0
    u_init_mps: float = 0.0
    blowup_z_m: float = 5.0
    blowup_u_mps: float = 1e4


EXP_B_G1_MASS = ExpBConfig(
    case_id="b_g1_mass",
    mass_kg=32.23893,
    mass_role="G1 whole-body mass reference (matches E3b free_sinkage_bench; gravity counted once in F_load)",
    peak_load_N=350.0,
    pull_load_N=-40.0,
    push_end_s=0.30,
    duration_s=0.40,
)

EXP_B_SMALL_MASS_STRESS = ExpBConfig(
    case_id="b_small_mass_stress",
    mass_kg=0.60,
    mass_role="Small-mass stiff-damping stress test (probes h*c/m & explicit oscillation; NOT whole-body equivalent mass)",
    peak_load_N=350.0,
    pull_load_N=-40.0,
    push_end_s=0.30,
    duration_s=0.40,
)


def prescribed_vertical_load(t: float, cfg: ExpBConfig) -> float:
    """Smooth C1 external downward load F_load(t) [N] (gravity already included once)."""
    if t <= 0.0 or t >= cfg.duration_s:
        return 0.0
    if t <= cfg.push_end_s:
        s = t / cfg.push_end_s
        return cfg.peak_load_N * (math.sin(math.pi * s) ** 2)
    rem = cfg.duration_s - cfg.push_end_s
    if rem <= 0.0:
        return 0.0
    s = (t - cfg.push_end_s) / rem
    return cfg.pull_load_N * (math.sin(math.pi * s) ** 2)


def run_exp_b_single(
    dt_ms: float,
    cfg: ExpBConfig = EXP_B_G1_MASS,
    integrator: str = "semi_implicit_viscous",
    params: MudConstitutiveParams = TABLE_S1_VERTICAL[25],
    assumptions: UnresolvedAssumptions = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02),
    sole: G1SoleGeometry = G1SoleGeometry(),
) -> Tuple[RunMetrics, Dict[str, np.ndarray]]:
    """Integrate 1-DOF vertical mass block on W25 raw D4-A mud with exact momentum closure logging."""
    if integrator not in ("explicit_viscous", "semi_implicit_viscous"):
        raise ValueError(f"Unknown integrator: {integrator!r}")

    dt_s = dt_ms * 1e-3
    n_steps = int(round(cfg.duration_s / dt_s))
    if abs(n_steps * dt_s - cfg.duration_s) > 1e-12:
        raise ValueError(f"duration_s={cfg.duration_s} is not an exact multiple of dt_s={dt_s}")

    area = float(sole.flat_area)
    c_mud_full = area * params.eta_inf / assumptions.Lc
    ch = ScalarMudChannel(params, assumptions, sigma_Y_mode="table")

    # Nodal arrays (length N+1 at t_k = k * dt_s)
    ts = np.arange(n_steps + 1, dtype=np.float64) * dt_s
    zs = np.full(n_steps + 1, np.nan, dtype=np.float64)
    us = np.full(n_steps + 1, np.nan, dtype=np.float64)
    F_muds_node = np.full(n_steps + 1, np.nan, dtype=np.float64)
    F_suctions_node = np.full(n_steps + 1, np.nan, dtype=np.float64)

    # Step-applied arrays (length N on interval [k*dt_s, (k+1)*dt_s], t_step_mid_s = (k+0.5)*dt_s)
    t_step_mid = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt_s
    F_load_mid = np.full(n_steps, np.nan, dtype=np.float64)
    F_mud_step_applied = np.full(n_steps, np.nan, dtype=np.float64)
    step_lin_mom_res = np.full(n_steps, np.nan, dtype=np.float64)

    z = float(cfg.z_init_m)
    u = float(cfg.u_init_mps)
    zs[0] = z
    us[0] = u
    F_muds_node[0] = 0.0
    F_suctions_node[0] = 0.0

    diverged = False
    div_step: Optional[int] = None
    div_time: Optional[float] = None
    anomalies: List[str] = []
    max_hc_over_m = 0.0

    for k in range(n_steps):
        t_mid = float(t_step_mid[k])
        F_req = prescribed_vertical_load(t_mid, cfg)
        F_load_mid[k] = F_req

        if z > 0.0:
            gamma_cur = z / assumptions.Lc
            sig_b = params.alpha * (gamma_cur ** params.n)
            sig_s = gate_H(u / assumptions.Lc, assumptions.nu) * ch.state.s if ch.state.suction_active else 0.0
            F_nonvisc = area * (sig_b + ch.state.q + sig_s)
            c_mud = c_mud_full
        else:
            F_nonvisc = 0.0
            c_mud = 0.0

        hc_m = dt_s * c_mud / cfg.mass_kg
        if hc_m > max_hc_over_m:
            max_hc_over_m = hc_m

        if integrator == "explicit_viscous":
            F_applied_k = F_nonvisc + c_mud * u
            u1 = u + (dt_s / cfg.mass_kg) * (F_req - F_applied_k)
        else:
            u1 = (cfg.mass_kg * u + dt_s * (F_req - F_nonvisc)) / (cfg.mass_kg + dt_s * c_mud)
            # Directly from constitutive terms at the velocity used by the solver (NOT back-solved from du)
            F_applied_k = F_nonvisc + c_mud * u1

        z1 = z + 0.5 * (u + u1) * dt_s
        F_mud_step_applied[k] = F_applied_k
        step_lin_mom_res[k] = cfg.mass_kg * (u1 - u) - dt_s * (F_req - F_applied_k)

        if not (math.isfinite(z1) and math.isfinite(u1) and math.isfinite(F_applied_k)):
            diverged = True
            div_step = k + 1
            div_time = (k + 1) * dt_s
            anomalies.append("non_finite_state")
            break
        if abs(z1) > cfg.blowup_z_m or abs(u1) > cfg.blowup_u_mps:
            diverged = True
            div_step = k + 1
            div_time = (k + 1) * dt_s
            anomalies.append(f"numerical_blowup(z={z1:.3e}m,u={u1:.3e}m/s)")
            zs[k + 1] = z1
            us[k + 1] = u1
            break

        out, _ = ch.step(
            z,
            u,
            z1,
            u1,
            dt_s,
            d_mid=0.5 * (z + z1),
            u_mid=0.5 * (u + u1),
            release_on_zero=True,
        )
        F_mud_node_1 = area * out.sigma_tot if (out.in_contact and z1 > 0.0) else 0.0
        F_suc_node_1 = area * out.sigma_s_gated if (out.in_contact and z1 > 0.0) else 0.0

        if not math.isfinite(F_mud_node_1):
            diverged = True
            div_step = k + 1
            div_time = (k + 1) * dt_s
            anomalies.append("non_finite_force")
            break

        z, u = z1, u1
        zs[k + 1] = z
        us[k + 1] = u
        F_muds_node[k + 1] = F_mud_node_1
        F_suctions_node[k + 1] = F_suc_node_1

    is_finite = bool(
        (not diverged)
        and np.all(np.isfinite(zs))
        and np.all(np.isfinite(F_mud_step_applied))
        and np.all(np.isfinite(F_muds_node))
    )
    if not is_finite and not anomalies:
        anomalies.append("non_finite_trace")

    if is_finite:
        max_step_mom_err = float(np.max(np.abs(step_lin_mom_res)))
        cum_mom_err = float(
            abs(cfg.mass_kg * (us[-1] - us[0]) - dt_s * float(np.sum(F_load_mid - F_mud_step_applied)))
        )
        net_imp_step = float(np.sum(F_mud_step_applied) * dt_s)
        neg_imp_step = float(np.sum(np.minimum(F_mud_step_applied, 0.0)) * dt_s)
        abs_imp_step = float(np.sum(np.abs(F_mud_step_applied)) * dt_s)
        nodal_peak = float(np.max(F_muds_node))
        nodal_net_imp = trapz_integral(ts, F_muds_node)
        nodal_neg_imp = piecewise_linear_negative_integral(ts, F_muds_node)
    else:
        max_step_mom_err = float("nan")
        cum_mom_err = float("nan")
        net_imp_step = float("nan")
        neg_imp_step = float("nan")
        abs_imp_step = float("nan")
        nodal_peak = None
        nodal_net_imp = None
        nodal_neg_imp = None

    metrics = RunMetrics(
        case_id=cfg.case_id,
        integrator=integrator,
        dt_ms=dt_ms,
        dt_s=dt_s,
        duration_s=cfg.duration_s,
        n_steps=n_steps,
        is_finite=is_finite,
        diverged=diverged,
        anomaly_flags=anomalies,
        divergence_step=div_step,
        divergence_time_s=div_time,
        force_source="step_applied",
        max_sinkage_mm=float(np.max(np.maximum(0.0, zs)) * 1000.0) if is_finite else float("nan"),
        max_center_sinkage_mm=float(np.max(zs) * 1000.0) if is_finite else float("nan"),
        final_sinkage_mm=float(max(0.0, zs[-1]) * 1000.0) if is_finite else float("nan"),
        peak_force_N=float(np.max(F_mud_step_applied)) if is_finite else float("nan"),
        min_force_N=float(np.min(F_mud_step_applied)) if is_finite else float("nan"),
        net_impulse_Ns=net_imp_step,
        neg_impulse_Ns=neg_imp_step,
        total_abs_impulse_Ns=abs_imp_step,
        nodal_peak_force_N=nodal_peak,
        nodal_net_impulse_Ns=nodal_net_imp,
        nodal_neg_impulse_Ns=nodal_neg_imp,
        max_step_lin_mom_err_Ns=max_step_mom_err,
        cum_lin_mom_err_Ns=cum_mom_err,
        vel_reversal_count=count_oscillation_reversals(us) if is_finite else 0,
        force_reversal_count=count_oscillation_reversals(F_mud_step_applied) if is_finite else 0,
        max_hc_over_m=max_hc_over_m,
    )
    traces = {
        "t_s": ts,
        "t_step_mid_s": t_step_mid,
        "z_m": zs,
        "z_deep_m": np.maximum(0.0, zs),
        "u_mps": us,
        "F_mud_z_step_applied_N": F_mud_step_applied,
        "F_load_mid_N": F_load_mid,
        "step_lin_mom_res_Ns": step_lin_mom_res,
        "F_mud_z_node_N": F_muds_node,
        "F_suction_z_node_N": F_suctions_node,
    }
    return metrics, traces


def run_exp_b_suite(
    dt_ms_list: Sequence[float] = DEFAULT_DT_MS,
    integrators: Sequence[str] = ("explicit_viscous", "semi_implicit_viscous"),
) -> Dict[str, Any]:
    """Run Experiment B (G1 mass + small-mass stiff-damping stress test) across dt and integrators."""
    out: Dict[str, Any] = {}
    for cfg in (EXP_B_G1_MASS, EXP_B_SMALL_MASS_STRESS):
        out[cfg.case_id] = {"config": cfg, "integrators": {}}
        for integ in integrators:
            metrics_list: List[RunMetrics] = []
            traces_list: List[Dict[str, np.ndarray]] = []
            for dt_ms in dt_ms_list:
                m, tr = run_exp_b_single(dt_ms=dt_ms, cfg=cfg, integrator=integ)
                metrics_list.append(m)
                traces_list.append(tr)
            gates = evaluate_dt_sweep(metrics_list, traces_list)
            out[cfg.case_id]["integrators"][integ] = {
                "metrics": metrics_list,
                "traces": traces_list,
                "gates": gates,
            }
    return out
