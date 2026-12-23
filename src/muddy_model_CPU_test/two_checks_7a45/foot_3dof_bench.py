"""Task B (7a45): 8-patch single-foot mud bench with 1-DOF prescribed-angle & true 3-DOF (z, pitch, roll) dynamics.

Strict physics guarantees:
  - Uses official G1 ankle_roll_link/Cube 4x2 = 8-patch sole discretization (flat_area = 0.013297407 m^2).
  - Core normal constitutive law is unmodified D4-A (ScalarMudChannel) per patch, each maintaining its own
    independent (d_i, u_i, xi_i, q_i, s_i, gamma0_i) state.
  - Explicitly separates `viscous_mode="exact_d4a"` vs `viscous_mode="e5_0p6kg_approx"` so E5's 0.6 kg
    implicit-viscous approximation is never conflated with exact D4-A.
  - Gravity is counted ONCE (already inside F_load_N(t)); never leaks target depth or target effective area.
  - Generalized moments (Q_pitch, Q_roll) derived via exact virtual work from sum_i (r_i - r_c) x F_i.
  - True 3-DOF mode tracks reference attitude (theta_ref, phi_ref) through pre-declared finite ankle
    angular stiffness/damping (K_pitch, C_pitch, K_roll, C_roll) — explicitly a conditional diagnostic,
    NOT a claim to recover true closed-loop ankle actuation torque.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
MUD_ROOT = THIS_DIR.parent
for p in (str(MUD_ROOT), str(MUD_ROOT / "e3b_bearing")):
    if p not in sys.path:
        sys.path.insert(0, p)

from core import ScalarMudChannel, gate_H
from load_extractor import G1SoleGeometry, quat_wxyz_to_rotmat
from params import MudConstitutiveParams, UnresolvedAssumptions


def quat_wxyz_to_pitch_roll(q_wxyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract sole pitch (theta, + = toe down) and roll (phi, + = right edge down) from wxyz quaternion.

    Exact mapping matching R = R_z(yaw) @ R_y(theta) @ R_x(phi):
      R[2, 0] = -sin(theta)  =>  theta = -arcsin(clip(R[2, 0], -1, 1))
      R[2, 1] =  cos(theta)*sin(phi), R[2, 2] = cos(theta)*cos(phi)  =>  phi = atan2(R[2, 1], R[2, 2])
    Check: for sole local offset dp = (dx, dy, 0), world z-offset is:
      (R @ dp)[2] = R[2, 0]*dx + R[2, 1]*dy = -sin(theta)*dx + cos(theta)*sin(phi)*dy.
    """
    R = quat_wxyz_to_rotmat(q_wxyz)
    sin_th = np.clip(-R[..., 2, 0], -1.0, 1.0)
    theta = np.arcsin(sin_th)
    phi = np.arctan2(R[..., 2, 1], R[..., 2, 2])
    return theta, phi


@dataclass(frozen=True)
class Foot3DOFConfig:
    m_bench_kg: float = 32.23893       # Total robot mass matching E3b 1D bench (gravity already in F_load)
    I_pitch_kgm2: float = 0.008        # Effective foot+ankle pitch inertia (ankle_roll_link + ankle drive reflected)
    I_roll_kgm2: float = 0.004         # Effective foot+ankle roll inertia
    K_pitch_Nm_rad: float = 20.0       # Pre-declared ankle pitch tracking stiffness (env.yaml G1 ankle Kp=20)
    C_pitch_Nms_rad: float = 2.0       # Pre-declared ankle pitch damping (env.yaml G1 ankle Kd=2)
    K_roll_Nm_rad: float = 20.0
    C_roll_Nms_rad: float = 2.0
    viscous_mode: str = "exact_d4a"    # "exact_d4a" or "e5_0p6kg_approx"
    e5_ankle_mass_kg: float = 0.6      # Only used when viscous_mode == "e5_0p6kg_approx"
    e5_ref_dt_s: float = 0.001         # E5 original physics dt used for 0.6 kg viscous scaling
    suction_enabled: bool = True
    angle_limit_rad: float = 0.75      # Safety bound against unphysical 90-deg flip


def just_touching_z_c0(theta0_rad: float, phi0_rad: float, sole: G1SoleGeometry = G1SoleGeometry()) -> float:
    """Compute exact sole-center sinkage z_c0 where the deepest patch sits at d = 0.0 (uses ONLY angles & geometry)."""
    dxs, dys, _ = _sole_patch_offsets(sole)
    rel_depths = math.sin(theta0_rad) * dxs - math.cos(theta0_rad) * math.sin(phi0_rad) * dys
    return float(-np.max(rel_depths))


def _sole_patch_offsets(sole: G1SoleGeometry) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return 8 patch offsets (dx_i, dy_i) relative to sole center (x_c, 0, z_sole) and patch_area."""
    x_c = 0.5 * (sole.x_min + sole.x_max)
    dxs, dys = [], []
    for j in (-1, 1):
        for i in range(4):
            px = sole.x_min + (i + 0.5) * sole.length / 4.0
            py = j * sole.width / 4.0
            dxs.append(px - x_c)
            dys.append(py)
    return np.array(dxs, dtype=np.float64), np.array(dys, dtype=np.float64), sole.flat_area / 8.0


def run_8patch_foot_bench(
    t_in: np.ndarray,
    F_load_N: np.ndarray,
    theta_ref_rad: np.ndarray,
    phi_ref_rad: np.ndarray,
    params: MudConstitutiveParams,
    mode: str = "prescribed_angles",  # "prescribed_angles" or "free_3dof"
    cfg: Foot3DOFConfig = Foot3DOFConfig(),
    sole: G1SoleGeometry = G1SoleGeometry(),
    assumptions: UnresolvedAssumptions = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02),
    dt_s: float = 5e-4,
    z_c_init_m: Optional[float] = None,
    z_dot_init_mps: float = 0.0,
) -> Dict[str, Any]:
    """Integrate 8-patch single-foot mud bench (prescribed-angle 1-DOF OR true 3-DOF heave+pitch+roll).

    Inputs are STRICTLY (t_in, F_load_N, theta_ref_rad, phi_ref_rad) — ZERO depth or area leakage!
    When z_c_init_m is None (default), uses just_touching_z_c0(theta_ref[0], phi_ref[0], sole).
    """
    if mode not in ("prescribed_angles", "free_3dof"):
        raise ValueError(f"Unknown mode: {mode}")

    t0, t1 = float(t_in[0]), float(t_in[-1])
    n_steps = max(1, int(round((t1 - t0) / dt_s)))
    h = (t1 - t0) / n_steps

    dxs, dys, dA = _sole_patch_offsets(sole)
    n_p = len(dxs)
    channels = [ScalarMudChannel(params, assumptions, sigma_Y_mode="table") for _ in range(n_p)]

    # Precompute prescribed angular velocities for prescribed_angles mode
    th_dot_in = np.gradient(theta_ref_rad, t_in) if len(t_in) >= 2 else np.zeros_like(theta_ref_rad)
    ph_dot_in = np.gradient(phi_ref_rad, t_in) if len(t_in) >= 2 else np.zeros_like(phi_ref_rad)

    # State variables: sole-center sinkage z_c (downward +), pitch theta (+ toe down), roll phi (+ right edge down)
    th = float(theta_ref_rad[0])
    ph = float(phi_ref_rad[0])
    z_c = just_touching_z_c0(th, ph, sole) if z_c_init_m is None else float(z_c_init_m)
    z_dot = float(z_dot_init_mps)
    th_dot = float(th_dot_in[0]) if mode == "prescribed_angles" else 0.0
    ph_dot = float(ph_dot_in[0]) if mode == "prescribed_angles" else 0.0

    def _patch_kinematics(zc: float, zd: float, t_ang: float, p_ang: float, td: float, pd: float):
        st, ct = math.sin(t_ang), math.cos(t_ang)
        sp, cp = math.sin(p_ang), math.cos(p_ang)
        # Signed depth below mud surface z=0 (positive = submerged)
        d_raw = zc + st * dxs - ct * sp * dys
        d = np.maximum(0.0, d_raw)
        # Partial derivatives dd_i/dtheta and dd_i/dphi
        dd_dth = ct * dxs + st * sp * dys
        dd_dph = -ct * cp * dys
        u = zd + dd_dth * td + dd_dph * pd
        return d, d_raw, u, dd_dth, dd_dph

    d_prev, _, u_prev, _, _ = _patch_kinematics(z_c, z_dot, th, ph, th_dot, ph_dot)

    ts = np.empty(n_steps + 1, dtype=np.float64)
    z_cs = np.empty(n_steps + 1, dtype=np.float64)
    z_deeps = np.empty(n_steps + 1, dtype=np.float64)
    z_dots = np.empty(n_steps + 1, dtype=np.float64)
    ths = np.empty(n_steps + 1, dtype=np.float64)
    phs = np.empty(n_steps + 1, dtype=np.float64)
    area_fracs = np.empty(n_steps + 1, dtype=np.float64)
    F_muds = np.empty(n_steps + 1, dtype=np.float64)
    F_loads = np.empty(n_steps + 1, dtype=np.float64)
    tau_pitches = np.empty(n_steps + 1, dtype=np.float64)
    tau_rolls = np.empty(n_steps + 1, dtype=np.float64)
    patch_depths = np.empty((n_steps + 1, n_p), dtype=np.float64)

    ts[0] = t0; z_cs[0] = z_c; z_deeps[0] = float(np.max(d_prev)); z_dots[0] = z_dot
    ths[0] = th; phs[0] = ph; area_fracs[0] = float(np.mean(d_prev > 0.0))
    F_muds[0] = 0.0; F_loads[0] = float(F_load_N[0]); tau_pitches[0] = 0.0; tau_rolls[0] = 0.0
    patch_depths[0] = d_prev

    c_patch_raw = dA * params.eta_inf / assumptions.Lc
    if cfg.viscous_mode == "e5_0p6kg_approx":
        m_patch_e5 = cfg.e5_ankle_mass_kg / n_p
        # Use E5's fixed original physics dt (0.001 s) so the approximation factor is dt-invariant
        visc_scale_e5 = 1.0 / (1.0 + cfg.e5_ref_dt_s * c_patch_raw / max(m_patch_e5, 1e-6))
    else:
        visc_scale_e5 = 1.0

    angle_limit_hits = 0
    air_vel_clamp_hits = 0

    for k in range(n_steps):
        tk = t0 + k * h
        tk1 = t0 + (k + 1) * h
        tkm = 0.5 * (tk + tk1)
        F_req = float(np.interp(tkm, t_in, F_load_N))
        th_ref_k = float(np.interp(tkm, t_in, theta_ref_rad))
        ph_ref_k = float(np.interp(tkm, t_in, phi_ref_rad))

        # Current patch states for semi-implicit predictor
        d_cur, _, u_cur, dd_dth, dd_dph = _patch_kinematics(z_c, z_dot, th, ph, th_dot, ph_dot)
        sub = d_cur > 0.0

        # Non-viscous part of mud force per patch (bearing + q + gated suction)
        f_const = np.zeros(n_p, dtype=np.float64)
        c_eff = np.zeros(n_p, dtype=np.float64)
        for i in range(n_p):
            if sub[i]:
                gam = d_cur[i] / assumptions.Lc
                sig_b = params.alpha * (gam ** params.n)
                sig_s = (gate_H(u_cur[i] / assumptions.Lc, assumptions.nu) * channels[i].state.s) if (cfg.suction_enabled and channels[i].state.suction_active) else 0.0
                f_const[i] = dA * (sig_b + channels[i].state.q + sig_s)
                c_eff[i] = c_patch_raw * visc_scale_e5

        if mode == "prescribed_angles":
            th1 = float(np.interp(tk1, t_in, theta_ref_rad))
            ph1 = float(np.interp(tk1, t_in, phi_ref_rad))
            th_dot1 = float(np.interp(tk1, t_in, th_dot_in))
            ph_dot1 = float(np.interp(tk1, t_in, ph_dot_in))
            # Implicit linear viscous damping in vertical z_dot (including angle-velocity coupling term)
            u_ang_cur = dd_dth * 0.5 * (th_dot + th_dot1) + dd_dph * 0.5 * (ph_dot + ph_dot1)
            F_const_tot = float(np.sum(f_const + c_eff * u_ang_cur))
            C_z_tot = float(np.sum(c_eff))
            z_dot1 = (cfg.m_bench_kg * z_dot + h * (F_req - F_const_tot)) / (cfg.m_bench_kg + h * C_z_tot)
            z_c1 = z_c + 0.5 * (z_dot + z_dot1) * h
            # Prevent floating below surface when completely unloaded in air
            d_chk, _, _, _, _ = _patch_kinematics(z_c1, z_dot1, th1, ph1, th_dot1, ph_dot1)
            if not np.any(d_chk > 0.0) and F_req <= 0.0 and z_dot1 < 0.0:
                z_dot1 = 0.0
                air_vel_clamp_hits += 1
        else:
            # True 3-DOF coupled semi-implicit step for v = [z_dot, th_dot, ph_dot]^T
            # M_diag * (v1 - v0) = h * (F_ext - F_mud_const - D_mud * v1 - K_ang * (q - q_ref) - C_ang * v1)
            J = np.stack([np.ones(n_p), dd_dth, dd_dph], axis=1)  # (8, 3), u_i = J @ v
            D_mud = (J.T * c_eff) @ J  # 3x3 symmetric positive semidefinite viscous damping matrix!
            M_mat = np.diag([cfg.m_bench_kg, cfg.I_pitch_kgm2, cfg.I_roll_kgm2])
            C_ang = np.diag([0.0, cfg.C_pitch_Nms_rad, cfg.C_roll_Nms_rad])
            # Include implicit stiffness h^2 * K_ang on diagonal for unconditional ankle PD stability
            K_ang = np.diag([0.0, cfg.K_pitch_Nm_rad, cfg.K_roll_Nm_rad])
            A_mat = M_mat + h * (D_mud + C_ang) + (h * h) * K_ang

            # Generalized external force: [F_req, K_p*(th_ref - th), K_r*(ph_ref - ph)] - J^T @ f_const
            f_ext = np.array([
                F_req,
                cfg.K_pitch_Nm_rad * (th_ref_k - th),
                cfg.K_roll_Nm_rad * (ph_ref_k - ph),
            ], dtype=np.float64)
            f_mud_gen = J.T @ f_const
            v0 = np.array([z_dot, th_dot, ph_dot], dtype=np.float64)
            rhs = M_mat @ v0 + h * (f_ext - f_mud_gen)
            v1 = np.linalg.solve(A_mat, rhs)

            z_dot1, th_dot1, ph_dot1 = float(v1[0]), float(v1[1]), float(v1[2])
            z_c1 = z_c + 0.5 * (z_dot + z_dot1) * h
            th_raw = th + 0.5 * (th_dot + th_dot1) * h
            ph_raw = ph + 0.5 * (ph_dot + ph_dot1) * h
            if abs(th_raw) > cfg.angle_limit_rad or abs(ph_raw) > cfg.angle_limit_rad:
                angle_limit_hits += 1
            th1 = float(np.clip(th_raw, -cfg.angle_limit_rad, cfg.angle_limit_rad))
            ph1 = float(np.clip(ph_raw, -cfg.angle_limit_rad, cfg.angle_limit_rad))

        # Advance each of the 8 D4-A mud channels independently with exact patch kinematics
        d1, _, u1, dd_dth1, dd_dph1 = _patch_kinematics(z_c1, z_dot1, th1, ph1, th_dot1, ph_dot1)
        f_patches = np.zeros(n_p, dtype=np.float64)
        for i in range(n_p):
            out, _ = channels[i].step(
                float(d_prev[i]), float(u_prev[i]), float(d1[i]), float(u1[i]), h,
                d_mid=0.5 * (float(d_prev[i]) + float(d1[i])),
                u_mid=0.5 * (float(u_prev[i]) + float(u1[i])),
                release_on_zero=True,
            )
            if not out.in_contact or d1[i] <= 0.0:
                f_patches[i] = 0.0
                if not cfg.suction_enabled:
                    channels[i].state.s = 0.0
                    channels[i].state.suction_active = False
            else:
                sig_s = out.sigma_s_gated if cfg.suction_enabled else 0.0
                if not cfg.suction_enabled:
                    channels[i].state.s = 0.0
                    channels[i].state.suction_active = False
                sig_visc = params.eta_inf * (float(u1[i]) * visc_scale_e5 / assumptions.Lc)
                f_patches[i] = dA * (out.sigma_b + channels[i].state.q + sig_visc + sig_s)

        F_mud_1 = float(np.sum(f_patches))
        # Exact restoring moments about sole center via virtual work: Q_th = -sum f_i * dd_i/dth
        tau_p_1 = float(-np.sum(f_patches * dd_dth1))
        tau_r_1 = float(-np.sum(f_patches * dd_dph1))

        z_c, z_dot, th, ph, th_dot, ph_dot = z_c1, z_dot1, th1, ph1, th_dot1, ph_dot1
        d_prev, u_prev = d1, u1

        ts[k + 1] = tk1; z_cs[k + 1] = z_c; z_deeps[k + 1] = float(np.max(d1)); z_dots[k + 1] = z_dot
        ths[k + 1] = th; phs[k + 1] = ph; area_fracs[k + 1] = float(np.mean(d1 > 0.0))
        F_muds[k + 1] = F_mud_1; F_loads[k + 1] = F_req
        tau_pitches[k + 1] = tau_p_1; tau_rolls[k + 1] = tau_r_1
        patch_depths[k + 1] = d1

    loaded = F_loads > 10.0
    if np.sum(loaded) >= 5:
        idx_l = np.where(loaded)[0]
        end_vel = float(np.mean(z_dots[idx_l[int(0.9 * len(idx_l)):]]))
    else:
        end_vel = float(z_dots[-1])

    peak_deep_idx = int(np.argmax(z_deeps))
    return {
        "mode": mode,
        "viscous_mode": cfg.viscous_mode,
        "dt_s": dt_s,
        "max_deepest_mm": round(float(z_deeps[peak_deep_idx] * 1000.0), 4),
        "center_at_deepest_mm": round(float(z_cs[peak_deep_idx] * 1000.0), 4),
        "max_center_mm": round(float(np.max(z_cs) * 1000.0), 4),
        "mean_area_frac": round(float(np.mean(area_fracs)), 4),
        "area_at_deepest_frac": round(float(area_fracs[peak_deep_idx]), 4),
        "max_abs_tau_pitch_Nm": round(float(np.max(np.abs(tau_pitches))), 4),
        "max_abs_tau_roll_Nm": round(float(np.max(np.abs(tau_rolls))), 4),
        "end_sink_vel_mps": round(end_vel, 6),
        "angle_limit_hits": int(angle_limit_hits),
        "air_vel_clamp_hits": int(air_vel_clamp_hits),
        "z_c_init_used_m": round(float(z_cs[0]), 6),
        "traces": {
            "t_s": ts, "z_c_m": z_cs, "z_deep_m": z_deeps, "z_dot_mps": z_dots,
            "theta_rad": ths, "phi_rad": phs, "area_frac": area_fracs,
            "F_mud_N": F_muds, "F_load_N": F_loads,
            "tau_pitch_Nm": tau_pitches, "tau_roll_Nm": tau_rolls,
            "patch_depths_m": patch_depths,
        },
    }
