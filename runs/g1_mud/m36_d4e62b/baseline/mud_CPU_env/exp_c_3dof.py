"""Experiment C: 3-DOF (z_c, pitch, roll) single-foot 4x2=8-patch bench on W25 raw D4-A.

Time layering & discrete 3-DOF momentum closure:
  - Nodal arrays (length N+1, timestamps t_s[k] = k*h):
      z_c_m, z_deep_m, z_dot_mps, theta_rad, phi_rad, theta_dot_rad_s, phi_dot_rad_s,
      F_mud_z_node_N, tau_pitch_node_Nm, tau_roll_node_Nm (post-step constitutive evaluation, reference only).
  - Step-applied arrays (length N, interval [k*h, (k+1)*h], timestamps t_step_mid_s[k] = (k+0.5)*h):
      * F_load_mid_N, M_pitch_ext_mid_Nm, M_roll_ext_mid_Nm (gravity counted ONCE inside F_load)
      * F_mud_z_step_applied_N, tau_pitch_step_applied_Nm, tau_roll_step_applied_Nm:
        computed directly from constitutive terms Q_mud_applied = -(J_k^T f_nonvisc + D_mud v_visc)
        with v_visc = v_k (explicit) or v_{k+1} (semi-implicit), NEVER back-solved from M*(v1-v0)/h!
      * tau_ankle_pitch_applied_Nm, tau_ankle_roll_applied_Nm: exact ankle PD torques applied by A_base.
      * step_mom_res (N, 3): M*(v_{k+1}-v_k) - h*(Q_ext_mid + Q_ankle_applied + Q_mud_applied).
  - Primary peak force, net impulse, and negative impulse gates use F_mud_z_step_applied_N.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mud_GPU_env.params import G1SoleGeometry, MudConstitutiveParams, TABLE_S1_VERTICAL, UnresolvedAssumptions
from mud_CPU_env.exp_a_prescribed import patch_depths_and_vels, sole_patch_offsets_center
from mud_CPU_env.exp_b_1dof import ExpBConfig, prescribed_vertical_load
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
class ExpCConfig:
    case_id: str
    description: str
    m_bench_kg: float = 32.23893
    I_pitch_kgm2: float = 0.008
    I_roll_kgm2: float = 0.004
    K_pitch_Nm_rad: float = 20.0
    C_pitch_Nms_rad: float = 2.0
    K_roll_Nm_rad: float = 20.0
    C_roll_Nms_rad: float = 2.0
    peak_load_N: float = 350.0
    pull_load_N: float = -40.0
    push_end_s: float = 0.30
    duration_s: float = 0.40
    eccentric_x_m: float = 0.0
    eccentric_y_m: float = 0.0
    z_c_init_m: float = 0.0
    z_dot_init_mps: float = 0.0
    theta_init_rad: float = 0.0
    phi_init_rad: float = 0.0
    theta_ref_rad: float = 0.0
    phi_ref_rad: float = 0.0
    blowup_z_m: float = 5.0
    blowup_v_lin: float = 1e4
    blowup_v_ang: float = 1e4
    flip_angle_rad: float = 0.5 * math.pi


EXP_C_FLAT_DEGENERACY = ExpCConfig(
    case_id="c_flat_degeneracy",
    description="Symmetric sole-center load, zero initial tilt; must degenerate identically to 1-DOF b_g1_mass.",
    eccentric_x_m=0.0,
    eccentric_y_m=0.0,
)

EXP_C_ECCENTRIC_POS = ExpCConfig(
    case_id="c_eccentric_pos",
    description="Eccentric load (+2.5 cm toe, -1.0 cm right edge) from level initial state.",
    eccentric_x_m=0.025,
    eccentric_y_m=-0.010,
)

EXP_C_ECCENTRIC_MIRROR = ExpCConfig(
    case_id="c_eccentric_mirror",
    description="Exact mirror of c_eccentric_pos (-2.5 cm heel, +1.0 cm left edge) from level initial state.",
    eccentric_x_m=-0.025,
    eccentric_y_m=0.010,
)


def _load_cfg_from_c(cfg: ExpCConfig) -> ExpBConfig:
    return ExpBConfig(
        case_id=cfg.case_id,
        mass_kg=cfg.m_bench_kg,
        mass_role="3DOF bench vertical mass",
        peak_load_N=cfg.peak_load_N,
        pull_load_N=cfg.pull_load_N,
        push_end_s=cfg.push_end_s,
        duration_s=cfg.duration_s,
    )


def run_exp_c_single(
    dt_ms: float,
    cfg: ExpCConfig = EXP_C_ECCENTRIC_POS,
    integrator: str = "semi_implicit_viscous",
    params: MudConstitutiveParams = TABLE_S1_VERTICAL[25],
    assumptions: UnresolvedAssumptions = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02),
    sole: G1SoleGeometry = G1SoleGeometry(),
) -> Tuple[RunMetrics, Dict[str, np.ndarray]]:
    """Integrate 3-DOF 4x2 single-foot bench on W25 raw D4-A mud with exact 3-DOF momentum closure."""
    if integrator not in ("explicit_viscous", "semi_implicit_viscous"):
        raise ValueError(f"Unknown integrator: {integrator!r}")

    dt_s = dt_ms * 1e-3
    n_steps = int(round(cfg.duration_s / dt_s))
    if abs(n_steps * dt_s - cfg.duration_s) > 1e-12:
        raise ValueError(f"duration_s={cfg.duration_s} is not an exact multiple of dt_s={dt_s}")

    dxs, dys, dA = sole_patch_offsets_center(sole)
    n_p = len(dxs)
    c_patch = dA * params.eta_inf / assumptions.Lc
    channels = [ScalarMudChannel(params, assumptions, sigma_Y_mode="table") for _ in range(n_p)]
    load_cfg = _load_cfg_from_c(cfg)

    M_mat = np.diag([cfg.m_bench_kg, cfg.I_pitch_kgm2, cfg.I_roll_kgm2]).astype(np.float64)
    C_ang = np.diag([0.0, cfg.C_pitch_Nms_rad, cfg.C_roll_Nms_rad]).astype(np.float64)
    K_ang = np.diag([0.0, cfg.K_pitch_Nm_rad, cfg.K_roll_Nm_rad]).astype(np.float64)
    A_base = M_mat + dt_s * C_ang + (dt_s * dt_s) * K_ang

    # Nodal arrays (length N+1 at t_k = k * dt_s)
    ts = np.arange(n_steps + 1, dtype=np.float64) * dt_s
    z_cs = np.full(n_steps + 1, np.nan, dtype=np.float64)
    z_deeps = np.full(n_steps + 1, np.nan, dtype=np.float64)
    z_dots = np.full(n_steps + 1, np.nan, dtype=np.float64)
    thetas = np.full(n_steps + 1, np.nan, dtype=np.float64)
    phis = np.full(n_steps + 1, np.nan, dtype=np.float64)
    th_dots = np.full(n_steps + 1, np.nan, dtype=np.float64)
    ph_dots = np.full(n_steps + 1, np.nan, dtype=np.float64)
    F_muds_node = np.full(n_steps + 1, np.nan, dtype=np.float64)
    F_suctions_node = np.full(n_steps + 1, np.nan, dtype=np.float64)
    tau_pitches_node = np.full(n_steps + 1, np.nan, dtype=np.float64)
    tau_rolls_node = np.full(n_steps + 1, np.nan, dtype=np.float64)

    # Step-applied arrays (length N on interval [k*dt_s, (k+1)*dt_s], t_step_mid_s = (k+0.5)*dt_s)
    t_step_mid = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt_s
    F_load_mid = np.full(n_steps, np.nan, dtype=np.float64)
    M_pitch_ext_mid = np.full(n_steps, np.nan, dtype=np.float64)
    M_roll_ext_mid = np.full(n_steps, np.nan, dtype=np.float64)
    F_mud_step_applied = np.full(n_steps, np.nan, dtype=np.float64)
    tau_pitch_step_applied = np.full(n_steps, np.nan, dtype=np.float64)
    tau_roll_step_applied = np.full(n_steps, np.nan, dtype=np.float64)
    tau_ankle_pitch_applied = np.full(n_steps, np.nan, dtype=np.float64)
    tau_ankle_roll_applied = np.full(n_steps, np.nan, dtype=np.float64)
    step_mom_res = np.full((n_steps, 3), np.nan, dtype=np.float64)

    z_c = float(cfg.z_c_init_m)
    z_dot = float(cfg.z_dot_init_mps)
    th = float(cfg.theta_init_rad)
    ph = float(cfg.phi_init_rad)
    th_dot = 0.0
    ph_dot = 0.0

    d_prev_raw, u_prev, _, _ = patch_depths_and_vels(z_c, z_dot, th, th_dot, ph, ph_dot, dxs, dys)

    z_cs[0] = z_c
    z_deeps[0] = float(np.max(np.maximum(0.0, d_prev_raw)))
    z_dots[0] = z_dot
    thetas[0] = th
    phis[0] = ph
    th_dots[0] = th_dot
    ph_dots[0] = ph_dot
    F_muds_node[0] = 0.0
    F_suctions_node[0] = 0.0
    tau_pitches_node[0] = 0.0
    tau_rolls_node[0] = 0.0

    diverged = False
    div_step: Optional[int] = None
    div_time: Optional[float] = None
    anomalies: List[str] = []
    max_hc_m = 0.0
    max_hc_Ip = 0.0
    max_hc_Ir = 0.0

    for k in range(n_steps):
        t_mid = float(t_step_mid[k])
        F_req = prescribed_vertical_load(t_mid, load_cfg)
        M_p_ext = F_req * cfg.eccentric_x_m
        M_r_ext = -F_req * cfg.eccentric_y_m
        F_load_mid[k] = F_req
        M_pitch_ext_mid[k] = M_p_ext
        M_roll_ext_mid[k] = M_r_ext

        d_cur_raw, u_cur, dd_dth, dd_dph = patch_depths_and_vels(z_c, z_dot, th, th_dot, ph, ph_dot, dxs, dys)
        sub = d_cur_raw > 0.0

        f_nonvisc = np.zeros(n_p, dtype=np.float64)
        c_eff = np.zeros(n_p, dtype=np.float64)
        for i in range(n_p):
            if sub[i]:
                gam = d_cur_raw[i] / assumptions.Lc
                sig_b = params.alpha * (gam ** params.n)
                sig_s = (
                    gate_H(u_cur[i] / assumptions.Lc, assumptions.nu) * channels[i].state.s
                    if channels[i].state.suction_active
                    else 0.0
                )
                f_nonvisc[i] = dA * (sig_b + channels[i].state.q + sig_s)
                c_eff[i] = c_patch

        J = np.stack([np.ones(n_p, dtype=np.float64), dd_dth, dd_dph], axis=1)  # (8, 3)
        D_mud = (J.T * c_eff) @ J

        max_hc_m = max(max_hc_m, dt_s * float(D_mud[0, 0]) / cfg.m_bench_kg)
        max_hc_Ip = max(max_hc_Ip, dt_s * float(D_mud[1, 1]) / cfg.I_pitch_kgm2)
        max_hc_Ir = max(max_hc_Ir, dt_s * float(D_mud[2, 2]) / cfg.I_roll_kgm2)

        v0 = np.array([z_dot, th_dot, ph_dot], dtype=np.float64)
        q_ext_only = np.array([F_req, M_p_ext, M_r_ext], dtype=np.float64)
        q_ankle_rhs = np.array(
            [
                0.0,
                cfg.K_pitch_Nm_rad * (cfg.theta_ref_rad - th),
                cfg.K_roll_Nm_rad * (cfg.phi_ref_rad - ph),
            ],
            dtype=np.float64,
        )
        q_mud_nonvisc = J.T @ f_nonvisc

        if integrator == "explicit_viscous":
            rhs = M_mat @ v0 + dt_s * (q_ext_only + q_ankle_rhs - q_mud_nonvisc - D_mud @ v0)
            v1 = np.linalg.solve(A_base, rhs)
            v_visc = v0
        else:
            A_mat = A_base + dt_s * D_mud
            rhs = M_mat @ v0 + dt_s * (q_ext_only + q_ankle_rhs - q_mud_nonvisc)
            v1 = np.linalg.solve(A_mat, rhs)
            v_visc = v1

        # Exact generalized mud force & ankle PD torque applied in step k (directly from constitutive terms)
        q_mud_resist = q_mud_nonvisc + D_mud @ v_visc  # [+F_mud_z, -tau_mud_pitch, -tau_mud_roll]
        q_mud_applied = -q_mud_resist
        q_ankle_applied = q_ankle_rhs - C_ang @ v1 - dt_s * (K_ang @ v1)

        F_mud_step_applied[k] = float(q_mud_resist[0])
        tau_pitch_step_applied[k] = float(q_mud_applied[1])
        tau_roll_step_applied[k] = float(q_mud_applied[2])
        tau_ankle_pitch_applied[k] = float(q_ankle_applied[1])
        tau_ankle_roll_applied[k] = float(q_ankle_applied[2])

        # Independent discrete momentum closure check: M*(v1 - v0) - h*(Q_ext + Q_ankle + Q_mud)
        step_mom_res[k] = M_mat @ (v1 - v0) - dt_s * (q_ext_only + q_ankle_applied + q_mud_applied)

        z_dot1, th_dot1, ph_dot1 = float(v1[0]), float(v1[1]), float(v1[2])
        z_c1 = z_c + 0.5 * (z_dot + z_dot1) * dt_s
        th1 = th + 0.5 * (th_dot + th_dot1) * dt_s
        ph1 = ph + 0.5 * (ph_dot + ph_dot1) * dt_s

        if not (
            math.isfinite(z_c1)
            and math.isfinite(th1)
            and math.isfinite(ph1)
            and math.isfinite(z_dot1)
            and math.isfinite(th_dot1)
            and math.isfinite(ph_dot1)
        ):
            diverged = True
            div_step = k + 1
            div_time = (k + 1) * dt_s
            anomalies.append("non_finite_state")
            break

        if (
            abs(z_c1) > cfg.blowup_z_m
            or abs(z_dot1) > cfg.blowup_v_lin
            or abs(th_dot1) > cfg.blowup_v_ang
            or abs(ph_dot1) > cfg.blowup_v_ang
        ):
            diverged = True
            div_step = k + 1
            div_time = (k + 1) * dt_s
            anomalies.append(f"numerical_blowup(z={z_c1:.3e},th={th1:.3e},ph={ph1:.3e})")
            z_cs[k + 1] = z_c1
            thetas[k + 1] = th1
            phis[k + 1] = ph1
            break

        if abs(th1) > cfg.flip_angle_rad or abs(ph1) > cfg.flip_angle_rad:
            diverged = True
            div_step = k + 1
            div_time = (k + 1) * dt_s
            anomalies.append(f"unphysical_angle_flip(th={math.degrees(th1):.2f}deg,ph={math.degrees(ph1):.2f}deg)")
            z_cs[k + 1] = z_c1
            thetas[k + 1] = th1
            phis[k + 1] = ph1
            break

        d1_raw, u1, dd_dth1, dd_dph1 = patch_depths_and_vels(z_c1, z_dot1, th1, th_dot1, ph1, ph_dot1, dxs, dys)
        f_patches = np.zeros(n_p, dtype=np.float64)
        f_suc_patches = np.zeros(n_p, dtype=np.float64)
        for i in range(n_p):
            out, _ = channels[i].step(
                float(d_prev_raw[i]),
                float(u_prev[i]),
                float(d1_raw[i]),
                float(u1[i]),
                dt_s,
                d_mid=0.5 * (float(d_prev_raw[i]) + float(d1_raw[i])),
                u_mid=0.5 * (float(u_prev[i]) + float(u1[i])),
                release_on_zero=True,
            )
            if out.in_contact and d1_raw[i] > 0.0:
                f_patches[i] = dA * out.sigma_tot
                f_suc_patches[i] = dA * out.sigma_s_gated

        F_mud_node_1 = float(np.sum(f_patches))
        F_suc_node_1 = float(np.sum(f_suc_patches))
        tau_p_node_1 = float(-np.sum(f_patches * dd_dth1))
        tau_r_node_1 = float(-np.sum(f_patches * dd_dph1))

        if not (math.isfinite(F_mud_node_1) and math.isfinite(tau_p_node_1) and math.isfinite(tau_r_node_1)):
            diverged = True
            div_step = k + 1
            div_time = (k + 1) * dt_s
            anomalies.append("non_finite_force_or_torque")
            break

        z_c, z_dot, th, ph, th_dot, ph_dot = z_c1, z_dot1, th1, ph1, th_dot1, ph_dot1
        d_prev_raw, u_prev = d1_raw, u1

        z_cs[k + 1] = z_c
        z_deeps[k + 1] = float(np.max(np.maximum(0.0, d1_raw)))
        z_dots[k + 1] = z_dot
        thetas[k + 1] = th
        phis[k + 1] = ph
        th_dots[k + 1] = th_dot
        ph_dots[k + 1] = ph_dot
        F_muds_node[k + 1] = F_mud_node_1
        F_suctions_node[k + 1] = F_suc_node_1
        tau_pitches_node[k + 1] = tau_p_node_1
        tau_rolls_node[k + 1] = tau_r_node_1

    is_finite = bool(
        (not diverged)
        and np.all(np.isfinite(z_deeps))
        and np.all(np.isfinite(F_mud_step_applied))
        and np.all(np.isfinite(F_muds_node))
    )
    if not is_finite and not anomalies:
        anomalies.append("non_finite_trace")

    if is_finite:
        max_step_lin_err = float(np.max(np.abs(step_mom_res[:, 0])))
        max_step_p_err = float(np.max(np.abs(step_mom_res[:, 1])))
        max_step_r_err = float(np.max(np.abs(step_mom_res[:, 2])))
        cum_lin_err = float(
            abs(cfg.m_bench_kg * (z_dots[-1] - z_dots[0]) - dt_s * float(np.sum(F_load_mid - F_mud_step_applied)))
        )
        cum_p_err = float(
            abs(
                cfg.I_pitch_kgm2 * (th_dots[-1] - th_dots[0])
                - dt_s * float(np.sum(M_pitch_ext_mid + tau_ankle_pitch_applied + tau_pitch_step_applied))
            )
        )
        cum_r_err = float(
            abs(
                cfg.I_roll_kgm2 * (ph_dots[-1] - ph_dots[0])
                - dt_s * float(np.sum(M_roll_ext_mid + tau_ankle_roll_applied + tau_roll_step_applied))
            )
        )
        net_imp_step = float(np.sum(F_mud_step_applied) * dt_s)
        neg_imp_step = float(np.sum(np.minimum(F_mud_step_applied, 0.0)) * dt_s)
        abs_imp_step = float(np.sum(np.abs(F_mud_step_applied)) * dt_s)
        nodal_peak = float(np.max(F_muds_node))
        nodal_net_imp = trapz_integral(ts, F_muds_node)
        nodal_neg_imp = piecewise_linear_negative_integral(ts, F_muds_node)
    else:
        max_step_lin_err = float("nan")
        max_step_p_err = float("nan")
        max_step_r_err = float("nan")
        cum_lin_err = float("nan")
        cum_p_err = float("nan")
        cum_r_err = float("nan")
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
        max_sinkage_mm=float(np.max(z_deeps) * 1000.0) if is_finite else float("nan"),
        max_center_sinkage_mm=float(np.max(z_cs) * 1000.0) if is_finite else float("nan"),
        final_sinkage_mm=float(z_deeps[-1] * 1000.0) if is_finite else float("nan"),
        peak_force_N=float(np.max(F_mud_step_applied)) if is_finite else float("nan"),
        min_force_N=float(np.min(F_mud_step_applied)) if is_finite else float("nan"),
        net_impulse_Ns=net_imp_step,
        neg_impulse_Ns=neg_imp_step,
        total_abs_impulse_Ns=abs_imp_step,
        nodal_peak_force_N=nodal_peak,
        nodal_net_impulse_Ns=nodal_net_imp,
        nodal_neg_impulse_Ns=nodal_neg_imp,
        max_step_lin_mom_err_Ns=max_step_lin_err,
        cum_lin_mom_err_Ns=cum_lin_err,
        max_step_pitch_ang_mom_err_Nms=max_step_p_err,
        cum_pitch_ang_mom_err_Nms=cum_p_err,
        max_step_roll_ang_mom_err_Nms=max_step_r_err,
        cum_roll_ang_mom_err_Nms=cum_r_err,
        max_abs_pitch_deg=float(np.rad2deg(np.max(np.abs(thetas)))) if is_finite else float("nan"),
        max_abs_roll_deg=float(np.rad2deg(np.max(np.abs(phis)))) if is_finite else float("nan"),
        final_pitch_deg=float(np.rad2deg(thetas[-1])) if is_finite else float("nan"),
        final_roll_deg=float(np.rad2deg(phis[-1])) if is_finite else float("nan"),
        max_abs_tau_pitch_Nm=float(np.max(np.abs(tau_pitch_step_applied))) if is_finite else float("nan"),
        max_abs_tau_roll_Nm=float(np.max(np.abs(tau_roll_step_applied))) if is_finite else float("nan"),
        vel_reversal_count=count_oscillation_reversals(z_dots) if is_finite else 0,
        force_reversal_count=count_oscillation_reversals(F_mud_step_applied) if is_finite else 0,
        max_hc_over_m=max_hc_m,
        max_hc_over_I_pitch=max_hc_Ip,
        max_hc_over_I_roll=max_hc_Ir,
    )
    traces = {
        "t_s": ts,
        "t_step_mid_s": t_step_mid,
        "z_c_m": z_cs,
        "z_deep_m": z_deeps,
        "z_dot_mps": z_dots,
        "theta_rad": thetas,
        "phi_rad": phis,
        "theta_dot_rad_s": th_dots,
        "phi_dot_rad_s": ph_dots,
        "F_mud_z_step_applied_N": F_mud_step_applied,
        "tau_pitch_step_applied_Nm": tau_pitch_step_applied,
        "tau_roll_step_applied_Nm": tau_roll_step_applied,
        "F_load_mid_N": F_load_mid,
        "M_pitch_ext_mid_Nm": M_pitch_ext_mid,
        "M_roll_ext_mid_Nm": M_roll_ext_mid,
        "tau_ankle_pitch_applied_Nm": tau_ankle_pitch_applied,
        "tau_ankle_roll_applied_Nm": tau_ankle_roll_applied,
        "step_mom_res": step_mom_res,
        "F_mud_z_node_N": F_muds_node,
        "F_suction_z_node_N": F_suctions_node,
        "tau_pitch_node_Nm": tau_pitches_node,
        "tau_roll_node_Nm": tau_rolls_node,
    }
    return metrics, traces


def run_exp_c_suite(
    dt_ms_list: Sequence[float] = DEFAULT_DT_MS,
    integrators: Sequence[str] = ("explicit_viscous", "semi_implicit_viscous"),
) -> Dict[str, Any]:
    """Run Experiment C (flat degeneracy + eccentric + mirror) across dt and integrators."""
    out: Dict[str, Any] = {}
    for cfg in (EXP_C_FLAT_DEGENERACY, EXP_C_ECCENTRIC_POS, EXP_C_ECCENTRIC_MIRROR):
        out[cfg.case_id] = {"config": cfg, "integrators": {}}
        for integ in integrators:
            metrics_list: List[RunMetrics] = []
            traces_list: List[Dict[str, np.ndarray]] = []
            for dt_ms in dt_ms_list:
                m, tr = run_exp_c_single(dt_ms=dt_ms, cfg=cfg, integrator=integ)
                metrics_list.append(m)
                traces_list.append(tr)
            gates = evaluate_dt_sweep(metrics_list, traces_list)
            out[cfg.case_id]["integrators"][integ] = {
                "metrics": metrics_list,
                "traces": traces_list,
                "gates": gates,
            }
    return out
