"""E3b single-foot 1D free vertical sinkage testbench & bearing boundary scanner.

Implements:
- Static immediate-bearing screening: alpha_min = F_design / (S_e * (z_max / Lc)^n)
- 1D dynamic free-sinkage bench with gravity counted ONCE (F_load already contains m*(g+a_z)):
      m_bench * z_ddot = F_load(t) - F_mud_z(z, z_dot) - F_hard_z(z, z_dot)
- Separate reporting of hard-bottom contact (never counted as mud self-bearing)
- Literature parameter sets (Table S1 W=25/35/45%) strictly separated from extrapolated scaling groups
- Boundary classification: sufficient / limited / critical / non_bearing
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure parent muddy_model_CPU_test is importable
PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from core import ScalarMudChannel, gate_H
from params import MudConstitutiveParams, TABLE_S1_VERTICAL, UnresolvedAssumptions
from load_extractor import G1SoleGeometry


def static_alpha_min(
    F_design_N: float,
    area_m2: float,
    z_max_m: float,
    Lc_m: float,
    n: float,
) -> float:
    """Plan §4.4 static screening: alpha_min = F_design / (S_e * (z_max / Lc)^n) [Pa]."""
    if area_m2 <= 0.0 or z_max_m <= 0.0 or Lc_m <= 0.0:
        raise ValueError("area_m2, z_max_m, Lc_m must be > 0")
    return float(F_design_N / (area_m2 * ((z_max_m / Lc_m) ** n)))


def scale_mud_strength(params: MudConstitutiveParams, scale_k: float, tag: str) -> MudConstitutiveParams:
    """Create an explicitly tagged [Extrapolated] parameter set scaling alpha, eta_m, eta_inf, sigma_Y by scale_k."""
    if scale_k <= 0.0:
        raise ValueError("scale_k must be > 0")
    return replace(
        params,
        name=f"{params.name}_extrap_k{scale_k:.3f}_{tag}",
        alpha=params.alpha * scale_k,
        eta_m=params.eta_m * scale_k,
        eta_inf=params.eta_inf * scale_k,
        sigma_Y_table=params.sigma_Y_table * scale_k,
    )


@dataclass
class FreeSinkageResult:
    param_name: str
    group_type: str  # "literature", "extrapolated", "hard_bottom_control"
    scale_k: float
    dt_s: float
    z_max_allowed_m: float
    hard_bottom_z_m: Optional[float]
    max_sinkage_m: float
    margin_Mz_m: float
    end_sink_vel_mps: float
    hard_bottom_hit: bool
    hard_bottom_max_force_N: float
    exceeded_z_max: bool
    exceed_time_s: Optional[float]
    load_track_rmse_N: float
    region: str  # "sufficient", "limited", "critical", "non_bearing", "hard_bottom_control"


def run_free_sinkage_1d(
    t_load: np.ndarray,
    F_load_N: np.ndarray,
    params: MudConstitutiveParams,
    area_m2: float = G1SoleGeometry().flat_area,
    assumptions: UnresolvedAssumptions = UnresolvedAssumptions(),
    z_max_allowed_m: float = 0.040,
    hard_bottom_z_m: Optional[float] = None,
    m_bench_kg: float = 32.23893,
    dt_s: float = 5e-4,
    sigma_Y_mode: str = "table",
    group_type: str = "literature",
    scale_k: float = 1.0,
    area_scale_series: Optional[np.ndarray] = None,
    hard_k_N_per_m: float = 2.0e5,
    hard_c_Ns_per_m: float = 2.0e3,
) -> Tuple[FreeSinkageResult, Dict[str, np.ndarray]]:
    """Integrate 1D vertical free sinkage under prescribed downward load F_load_N(t).

    Gravity is NOT added separately because F_load_N(t) = F_req(t) already includes M*(g + a_z).
    """
    t0_val, t1_val = float(t_load[0]), float(t_load[-1])
    n_steps = max(1, int(round((t1_val - t0_val) / dt_s)))
    h = (t1_val - t0_val) / n_steps

    ch = ScalarMudChannel(params, assumptions, sigma_Y_mode=sigma_Y_mode)
    z = 0.0
    u = 0.0  # downward positive

    ts = np.empty(n_steps + 1, dtype=np.float64)
    zs = np.empty(n_steps + 1, dtype=np.float64)
    us = np.empty(n_steps + 1, dtype=np.float64)
    F_muds = np.empty(n_steps + 1, dtype=np.float64)
    F_hards = np.empty(n_steps + 1, dtype=np.float64)
    F_loads = np.empty(n_steps + 1, dtype=np.float64)

    ts[0] = t0_val; zs[0] = 0.0; us[0] = 0.0
    F_muds[0] = 0.0; F_hards[0] = 0.0; F_loads[0] = float(F_load_N[0])

    exceed_t: Optional[float] = None
    hard_hit = False
    max_hard_F = 0.0

    for k in range(n_steps):
        tk = t0_val + k * h
        tk1 = t0_val + (k + 1) * h
        tkm = 0.5 * (tk + tk1)
        F_req_k = float(np.interp(tkm, t_load, F_load_N))
        a_scale = float(np.interp(tkm, t_load, area_scale_series)) if area_scale_series is not None else 1.0
        S_eff = max(1e-6, area_m2 * a_scale)

        # Evaluate current mud + hard-bottom force to advance velocity (semi-implicit with viscous damping stability)
        # Solve implicit linear damping step for eta_inf * (u / Lc) * S_eff to prevent stiff explicit oscillation
        gamma_cur = max(0.0, z / assumptions.Lc)
        sig_b = params.alpha * (gamma_cur ** params.n) if gamma_cur > 0.0 else 0.0
        sig_s = gate_H(u / assumptions.Lc, assumptions.nu) * ch.state.s if ch.state.suction_active else 0.0
        F_mud_const = S_eff * (sig_b + ch.state.q + sig_s) if z > 0.0 else 0.0
        c_mud = (S_eff * params.eta_inf / assumptions.Lc) if (z > 0.0 or F_req_k > 0.0) else 0.0

        F_hard_const = 0.0
        c_hard = 0.0
        if hard_bottom_z_m is not None and z > hard_bottom_z_m:
            hard_hit = True
            pen = z - hard_bottom_z_m
            F_hard_const = hard_k_N_per_m * pen
            c_hard = hard_c_Ns_per_m if u > 0.0 else 0.0

        # Implicit Euler on linear damping: (m + h*(c_mud + c_hard)) * u1 = m * u + h * (F_req_k - F_mud_const - F_hard_const)
        u1 = (m_bench_kg * u + h * (F_req_k - F_mud_const - F_hard_const)) / (m_bench_kg + h * (c_mud + c_hard))
        z1 = z + 0.5 * (u + u1) * h
        if z1 <= 0.0 and F_req_k <= 0.0:
            z1 = 0.0
            u1 = 0.0

        out, _ = ch.step(z, u, z1, u1, h, d_mid=0.5 * (z + z1), u_mid=0.5 * (u + u1), release_on_zero=True)
        F_mud_1 = S_eff * out.sigma_tot
        F_hard_1 = 0.0
        if hard_bottom_z_m is not None and z1 > hard_bottom_z_m:
            hard_hit = True
            F_hard_1 = hard_k_N_per_m * (z1 - hard_bottom_z_m) + hard_c_Ns_per_m * max(0.0, u1)
            max_hard_F = max(max_hard_F, F_hard_1)

        z, u = z1, u1
        ts[k + 1] = tk1; zs[k + 1] = z; us[k + 1] = u
        F_muds[k + 1] = F_mud_1; F_hards[k + 1] = F_hard_1; F_loads[k + 1] = F_req_k

        if exceed_t is None and z > z_max_allowed_m:
            exceed_t = tk1

    max_z = float(np.max(zs))
    margin_Mz = z_max_allowed_m - max_z
    # End sink velocity: average over last 10% of stance window (where F_load > 10 N)
    loaded_idx = np.where(F_loads > 10.0)[0]
    if len(loaded_idx) >= 5:
        tail = loaded_idx[int(0.9 * len(loaded_idx)):]
        end_vel = float(np.mean(us[tail]))
    else:
        end_vel = float(us[-1])

    # Load tracking error vs total reaction (F_mud + F_hard) on loaded window
    if len(loaded_idx) > 0:
        track_rmse = float(np.sqrt(np.mean((F_muds[loaded_idx] + F_hards[loaded_idx] - F_loads[loaded_idx]) ** 2)))
    else:
        track_rmse = 0.0

    # Classify region (hard bottom is NEVER classified as self-bearing success)
    if group_type == "hard_bottom_control" or hard_hit:
        region = "hard_bottom_control"
    elif max_z > z_max_allowed_m or end_vel > 0.02:
        region = "non_bearing"
    elif margin_Mz >= 0.015 and end_vel <= 0.005:
        region = "sufficient"
    elif margin_Mz >= 0.005:
        region = "limited"
    else:
        region = "critical"

    res = FreeSinkageResult(
        param_name=params.name,
        group_type=group_type,
        scale_k=round(scale_k, 4),
        dt_s=dt_s,
        z_max_allowed_m=z_max_allowed_m,
        hard_bottom_z_m=hard_bottom_z_m,
        max_sinkage_m=round(max_z, 6),
        margin_Mz_m=round(margin_Mz, 6),
        end_sink_vel_mps=round(end_vel, 6),
        hard_bottom_hit=hard_hit,
        hard_bottom_max_force_N=round(max_hard_F, 3),
        exceeded_z_max=max_z > z_max_allowed_m,
        exceed_time_s=round(exceed_t, 5) if exceed_t is not None else None,
        load_track_rmse_N=round(track_rmse, 3),
        region=region,
    )
    traces = {"t_s": ts, "z_m": zs, "u_mps": us, "F_mud_N": F_muds, "F_hard_N": F_hards, "F_load_N": F_loads}
    return res, traces
