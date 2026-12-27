"""M3.6 A-F reproducible CPU float64 verification experiments for whole-body semi-implicit viscous solver."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import mujoco
import numpy as np

from mud_GPU_env.params import G1SoleGeometry, TABLE_S1_VERTICAL, UnresolvedAssumptions
from mud_CPU_env.exp_a_prescribed import patch_depths_and_vels, sole_patch_offsets_center
from mud_CPU_env.exp_b_1dof import ExpBConfig, prescribed_vertical_load
from mud_CPU_env.exp_c_3dof import (
    EXP_C_ECCENTRIC_MIRROR,
    EXP_C_ECCENTRIC_POS,
    EXP_C_FLAT_DEGENERACY,
    ExpCConfig,
    run_exp_c_single,
)
from mud_CPU_env.exp_d_mujoco import DEFAULT_M3_CONTROL_NPZ, DEFAULT_META_PATH, DEFAULT_XML_PATH, _reset_to_m3_init
from mud_CPU_env.m36_mujoco_extract import (
    check_com_wrench_mapping,
    compute_central_fd_jacobian_z,
    compute_true_patch_z_velocities,
    extract_g1_linearization,
)
from mud_CPU_env.m36_solver import solve_whole_body_viscous_step
from mud_CPU_env.metrics import DEFAULT_DT_MS, sanitize_json_value

# Reuse frozen ScalarMudChannel and gate_H for independent M3.5 C step reconstruction in Exp B
import sys

_MUD_CPU_TEST_DIR = str(Path(__file__).resolve().parent.parent / "muddy_model_CPU_test")
if _MUD_CPU_TEST_DIR not in sys.path:
    sys.path.insert(0, _MUD_CPU_TEST_DIR)

from core import ScalarMudChannel, gate_H  # type: ignore  # noqa: E402


def run_m36_exp_a() -> Dict[str, Any]:
    """A: Single-mass pure damping & constant-force backward Euler analytic check (vs continuous ODE)."""
    sole = G1SoleGeometry()
    params = TABLE_S1_VERTICAL[25]
    assumptions = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)
    c_full = float(sole.flat_area * params.eta_inf / assumptions.Lc)

    h_ms_grid = list(DEFAULT_DT_MS) + [50.0]  # covers 5..0.078125 ms + large step 50 ms
    rows: List[Dict[str, Any]] = []
    all_pass = True

    for m_kg in (0.60, 32.23893):
        for c_val, c_label in ((c_full, "W25_full"), (0.0, "zero_damping")):
            for F_ext, f_label in ((0.0, "pure_damping"), (350.0, "const_force_350N")):
                v0 = 0.40
                for h_ms in h_ms_grid:
                    h_s = h_ms * 1e-3
                    res = solve_whole_body_viscous_step(
                        M=np.array([[m_kg]]),
                        v=np.array([v0]),
                        h=h_s,
                        J=np.array([[1.0]]),
                        c=np.array([c_val]),
                        Q_other=np.array([F_ext]),
                    )
                    v1_be_analytic = (m_kg * v0 + h_s * F_ext) / (m_kg + h_s * c_val)
                    f_visc_analytic = -c_val * v1_be_analytic
                    be_err = abs(float(res.v1[0]) - v1_be_analytic)
                    f_err = abs(float(res.patch_force_visc[0]) - f_visc_analytic)

                    # Continuous-time ODE exact solution (explicitly distinguished from discrete backward Euler!)
                    if c_val > 0.0:
                        v_cont = (F_ext / c_val) + (v0 - F_ext / c_val) * math.exp(-c_val * h_s / m_kg)
                    else:
                        v_cont = v0 + (F_ext / m_kg) * h_s
                    diff_vs_continuous = abs(float(res.v1[0]) - v_cont)

                    pure_non_inc = (res.delta_kinetic_energy_J <= 1e-15) if F_ext == 0.0 else None
                    ok = (
                        be_err < 1e-13
                        and f_err < 1e-10
                        and res.normalized_linear_residual < 1e-9
                        and res.momentum_residual_norm < 1e-12
                        and (pure_non_inc is not False)
                    )
                    all_pass = all_pass and ok
                    rows.append(
                        {
                            "mass_kg": m_kg,
                            "damping_case": c_label,
                            "load_case": f_label,
                            "dt_ms": h_ms,
                            "hc_over_m": h_s * c_val / m_kg,
                            "v1_solver": float(res.v1[0]),
                            "v1_be_analytic": v1_be_analytic,
                            "be_abs_err": be_err,
                            "v1_continuous_ode": v_cont,
                            "discrete_vs_continuous_diff": diff_vs_continuous,
                            "patch_force_err_N": f_err,
                            "norm_lin_res": res.normalized_linear_residual,
                            "mom_res_Ns": res.momentum_residual_norm,
                            "dissipation_J": res.viscous_dissipation_energy_J,
                            "delta_ke_J": res.delta_kinetic_energy_J,
                            "pass": ok,
                        }
                    )
    return sanitize_json_value(
        {
            "pass": all_pass,
            "n_cases": len(rows),
            "max_be_abs_err": max(r["be_abs_err"] for r in rows),
            "max_norm_lin_res": max(r["norm_lin_res"] for r in rows),
            "max_mom_res_Ns": max(r["mom_res_Ns"] for r in rows),
            "rows": rows,
        }
    )


def run_m36_exp_b(dt_ms_list: Sequence[float] = (5.0, 2.5, 1.25, 0.625, 0.3125, 0.15625, 0.078125)) -> Dict[str, Any]:
    """B: Independent step-by-step parity of new whole-body solver against untouched M3.5 C (semi-implicit)."""
    sole = G1SoleGeometry()
    params = TABLE_S1_VERTICAL[25]
    assumptions = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)
    dxs, dys, dA = sole_patch_offsets_center(sole)
    c_patch = dA * params.eta_inf / assumptions.Lc

    rows: List[Dict[str, Any]] = []
    all_pass = True

    for cfg in (EXP_C_FLAT_DEGENERACY, EXP_C_ECCENTRIC_POS, EXP_C_ECCENTRIC_MIRROR):
        load_cfg = ExpBConfig(
            case_id=cfg.case_id,
            mass_kg=cfg.m_bench_kg,
            mass_role="3DOF bench vertical mass",
            peak_load_N=cfg.peak_load_N,
            pull_load_N=cfg.pull_load_N,
            push_end_s=cfg.push_end_s,
            duration_s=cfg.duration_s,
        )
        M_mat = np.diag([cfg.m_bench_kg, cfg.I_pitch_kgm2, cfg.I_roll_kgm2]).astype(np.float64)
        C_ang = np.diag([0.0, cfg.C_pitch_Nms_rad, cfg.C_roll_Nms_rad]).astype(np.float64)
        K_ang = np.diag([0.0, cfg.K_pitch_Nm_rad, cfg.K_roll_Nm_rad]).astype(np.float64)

        for dt_ms in dt_ms_list:
            # 1. Run untouched M3.5 C legacy implementation
            m_leg, tr_leg = run_exp_c_single(dt_ms=dt_ms, cfg=cfg, integrator="semi_implicit_viscous")
            dt_s = dt_ms * 1e-3
            n_steps = m_leg.n_steps
            A_pd_extra = dt_s * C_ang + (dt_s * dt_s) * K_ang

            # 2. Independently run full trajectory stepping with NEW solve_whole_body_viscous_step
            channels = [ScalarMudChannel(params, assumptions, sigma_Y_mode="table") for _ in range(8)]
            z_c, z_dot, th, ph, th_dot, ph_dot = cfg.z_c_init_m, cfg.z_dot_init_mps, cfg.theta_init_rad, cfg.phi_init_rad, 0.0, 0.0
            d_prev_raw, u_prev, _, _ = patch_depths_and_vels(z_c, z_dot, th, th_dot, ph, ph_dot, dxs, dys)

            max_v1_err = 0.0
            max_F_err = 0.0
            max_tp_err = 0.0
            max_tr_err = 0.0
            max_lin_res = 0.0
            max_mom_res = 0.0

            for k in range(n_steps):
                t_mid = (k + 0.5) * dt_s
                F_req = prescribed_vertical_load(t_mid, load_cfg)
                M_p_ext = F_req * cfg.eccentric_x_m
                M_r_ext = -F_req * cfg.eccentric_y_m

                d_cur_raw, u_cur, dd_dth, dd_dph = patch_depths_and_vels(z_c, z_dot, th, th_dot, ph, ph_dot, dxs, dys)
                sub = d_cur_raw > 0.0
                f_nonvisc = np.zeros(8, dtype=np.float64)
                c_vec = np.zeros(8, dtype=np.float64)
                for i in range(8):
                    if sub[i]:
                        gam = d_cur_raw[i] / assumptions.Lc
                        sig_b = params.alpha * (gam ** params.n)
                        sig_s = (
                            gate_H(u_cur[i] / assumptions.Lc, assumptions.nu) * channels[i].state.s
                            if channels[i].state.suction_active
                            else 0.0
                        )
                        f_nonvisc[i] = dA * (sig_b + channels[i].state.q + sig_s)
                        c_vec[i] = c_patch

                J = np.stack([np.ones(8, dtype=np.float64), dd_dth, dd_dph], axis=1)
                q_ext_only = np.array([F_req, M_p_ext, M_r_ext], dtype=np.float64)
                q_ankle_rhs = np.array(
                    [0.0, cfg.K_pitch_Nm_rad * (cfg.theta_ref_rad - th), cfg.K_roll_Nm_rad * (cfg.phi_ref_rad - ph)],
                    dtype=np.float64,
                )
                q_mud_nonvisc = J.T @ f_nonvisc
                Q_other = q_ext_only + q_ankle_rhs - q_mud_nonvisc
                v0 = np.array([z_dot, th_dot, ph_dot], dtype=np.float64)

                res = solve_whole_body_viscous_step(
                    M=M_mat, v=v0, h=dt_s, J=J, c=c_vec, Q_other=Q_other, A_pd_extra=A_pd_extra
                )
                v1 = res.v1
                # Total generalized mud applied force = -q_mud_nonvisc + Q_visc
                q_mud_applied = -q_mud_nonvisc + res.Q_visc
                F_mud_applied = -float(q_mud_applied[0])
                tau_p_applied = float(q_mud_applied[1])
                tau_r_applied = float(q_mud_applied[2])

                v1_leg = np.array(
                    [tr_leg["z_dot_mps"][k + 1], tr_leg["theta_dot_rad_s"][k + 1], tr_leg["phi_dot_rad_s"][k + 1]],
                    dtype=np.float64,
                )
                max_v1_err = max(max_v1_err, float(np.max(np.abs(v1 - v1_leg))))
                max_F_err = max(max_F_err, abs(F_mud_applied - float(tr_leg["F_mud_z_step_applied_N"][k])))
                max_tp_err = max(max_tp_err, abs(tau_p_applied - float(tr_leg["tau_pitch_step_applied_Nm"][k])))
                max_tr_err = max(max_tr_err, abs(tau_r_applied - float(tr_leg["tau_roll_step_applied_Nm"][k])))
                max_lin_res = max(max_lin_res, res.normalized_linear_residual)
                max_mom_res = max(max_mom_res, res.momentum_residual_norm)

                z_c1 = z_c + 0.5 * (z_dot + float(v1[0])) * dt_s
                th1 = th + 0.5 * (th_dot + float(v1[1])) * dt_s
                ph1 = ph + 0.5 * (ph_dot + float(v1[2])) * dt_s
                d1_raw, u1, _, _ = patch_depths_and_vels(z_c1, float(v1[0]), th1, float(v1[1]), ph1, float(v1[2]), dxs, dys)
                for i in range(8):
                    channels[i].step(
                        float(d_prev_raw[i]),
                        float(u_prev[i]),
                        float(d1_raw[i]),
                        float(u1[i]),
                        dt_s,
                        d_mid=0.5 * (float(d_prev_raw[i]) + float(d1_raw[i])),
                        u_mid=0.5 * (float(u_prev[i]) + float(u1[i])),
                        release_on_zero=True,
                    )
                z_c, z_dot, th, ph, th_dot, ph_dot = z_c1, float(v1[0]), th1, ph1, float(v1[1]), float(v1[2])
                d_prev_raw, u_prev = d1_raw, u1

            ok = (
                max_v1_err < 1e-11
                and max_F_err < 1e-9
                and max_tp_err < 1e-10
                and max_tr_err < 1e-10
                and max_lin_res < 1e-9
                and max_mom_res < 1e-11
            )
            all_pass = all_pass and ok
            rows.append(
                {
                    "case_id": cfg.case_id,
                    "dt_ms": dt_ms,
                    "max_v1_diff": max_v1_err,
                    "max_F_applied_diff_N": max_F_err,
                    "max_tau_pitch_diff_Nm": max_tp_err,
                    "max_tau_roll_diff_Nm": max_tr_err,
                    "max_norm_lin_res": max_lin_res,
                    "max_mom_res": max_mom_res,
                    "pass": ok,
                }
            )

    return sanitize_json_value(
        {
            "pass": all_pass,
            "n_cases": len(rows),
            "max_v1_diff": max(r["max_v1_diff"] for r in rows),
            "max_F_applied_diff_N": max(r["max_F_applied_diff_N"] for r in rows),
            "max_tau_pitch_diff_Nm": max(r["max_tau_pitch_diff_Nm"] for r in rows),
            "max_tau_roll_diff_Nm": max(r["max_tau_roll_diff_Nm"] for r in rows),
            "rows": rows,
        }
    )


def _make_g1_test_configs(model: mujoco.MjModel, meta: Dict[str, Any]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Build deterministic G1 (qpos, qvel) configurations for C, D, E, F."""
    c_npz = np.load(DEFAULT_M3_CONTROL_NPZ, allow_pickle=False)
    m3_init = {
        "init_root_pos_w": np.asarray(c_npz["init_root_pos_w"][0], dtype=np.float64),
        "init_root_quat_wxyz": np.asarray(c_npz["init_root_quat_wxyz"][0], dtype=np.float64),
        "init_joint_pos": np.asarray(c_npz["init_joint_pos"][0], dtype=np.float64),
        "init_joint_vel": np.asarray(c_npz["init_joint_vel"][0], dtype=np.float64),
    }
    data = mujoco.MjData(model)
    _reset_to_m3_init(model, data, meta, m3_init)
    qp_air = data.qpos.copy()
    qv_air = np.zeros(model.nv, dtype=np.float64)

    # 1. Dual-foot full submersion (~25 mm) with non-zero base & joint velocities
    qp_dual = qp_air.copy()
    qp_dual[2] -= 0.045  # push both feet ~25 mm below z=0
    qv_dual = np.zeros(model.nv, dtype=np.float64)
    qv_dual[0:3] = [0.6, -0.1, -0.35]  # base linear vel (moving downward)
    qv_dual[3:6] = [0.15, -0.25, 0.20]  # base angular vel
    qv_dual[6:18] = np.linspace(-0.4, 0.4, 12)  # leg joint velocities

    # 2. Left-only submersion (lift right leg so right foot is airborne, left submerged 8/0)
    isaac_to_mj = np.asarray(meta["isaac_to_mj"], dtype=np.int64)
    qp_left = qp_dual.copy()
    qp_left[7 + int(isaac_to_mj[1])] -= 0.35   # right_hip_pitch_joint
    qp_left[7 + int(isaac_to_mj[12])] += 0.55  # right_knee_joint
    qv_left = qv_dual.copy()

    # 2b. Right-only submersion (lift left leg so left foot is airborne, right submerged 0/8)
    qp_right = qp_dual.copy()
    qp_right[7 + int(isaac_to_mj[0])] -= 0.35   # left_hip_pitch_joint
    qp_right[7 + int(isaac_to_mj[11])] += 0.55  # left_knee_joint
    qv_right = qv_dual.copy()

    # 3. Partial mixed contact (rotated base + tilted ankles so only subset of patches submerged)
    qp_partial = qp_air.copy()
    # Apply explicit 3D rotation (roll=5 deg, pitch=7 deg, yaw=-35 deg)
    r_rad, p_rad, y_rad = math.radians(5.0), math.radians(7.0), math.radians(-35.0)
    cr, sr = math.cos(0.5 * r_rad), math.sin(0.5 * r_rad)
    cp, sp = math.cos(0.5 * p_rad), math.sin(0.5 * p_rad)
    cy, sy = math.cos(0.5 * y_rad), math.sin(0.5 * y_rad)
    q_rot = np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )
    qp_partial[3:7] = q_rot / np.linalg.norm(q_rot)
    # Tilt left ankle pitch down and right ankle roll to get partial patch immersion
    qp_partial[7 + int(isaac_to_mj[15])] += 0.22  # left_ankle_pitch
    qp_partial[7 + int(isaac_to_mj[16])] -= 0.18  # right_ankle_pitch
    qp_partial[7 + int(isaac_to_mj[20])] += 0.12  # right_ankle_roll
    # Adjust pelvis height so deepest patch is ~12 mm below z=0 (partial immersion)
    data.qpos[:] = qp_partial
    mujoco.mj_kinematics(model, data)
    lin_tmp = extract_g1_linearization(model, data, qp_partial, qv_air)
    min_patch_z = float(np.min(lin_tmp.patch_pos_w[:, 2]))
    qp_partial[2] -= (min_patch_z + 0.012)
    qv_partial = np.zeros(model.nv, dtype=np.float64)
    qv_partial[0:3] = [0.35, 0.12, -0.25]
    qv_partial[3:6] = [-0.20, 0.30, -0.15]
    qv_partial[6:18] = np.linspace(0.3, -0.35, 12)

    return {
        "no_contact": (qp_air, qv_air),
        "dual_full": (qp_dual, qv_dual),
        "left_only": (qp_left, qv_left),
        "right_only": (qp_right, qv_right),
        "partial_mixed": (qp_partial, qv_partial),
    }


def run_m36_exp_c_and_d() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """C (G1 43x43 M & 16x43 J_z extraction) and D (central FD + true point vel + COM torque mapping)."""
    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    data = mujoco.MjData(model)
    configs = _make_g1_test_configs(model, meta)

    c_rows: List[Dict[str, Any]] = []
    d_rows: List[Dict[str, Any]] = []
    c_pass = True
    d_pass = True

    rng = np.random.default_rng(20261225)

    for cfg_name, (qp, qv) in configs.items():
        lin = extract_g1_linearization(model, data, qp, qv)
        eigs_M = np.linalg.eigvalsh(lin.M)
        min_eig_M = float(eigs_M[0])
        cond_M = float(eigs_M[-1] / max(eigs_M[0], 1e-15))
        sym_err_M = float(np.max(np.abs(lin.M - lin.M.T)))
        n_sub_L = int(np.sum(lin.submerged_mask[:8]))
        n_sub_R = int(np.sum(lin.submerged_mask[8:]))
        airborne_c_ok = bool(np.all(lin.c[~lin.submerged_mask] == 0.0))
        sub_c_ok = bool(np.allclose(lin.c[lin.submerged_mask], lin.c_patch_full, rtol=0.0, atol=1e-12)) if np.any(lin.submerged_mask) else True
        c_ok = (
            lin.nv == 43
            and lin.n_patches == 16
            and lin.M.shape == (43, 43)
            and lin.J_z.shape == (16, 43)
            and min_eig_M > 0.0
            and sym_err_M < 1e-12
            and airborne_c_ok
            and sub_c_ok
        )
        c_pass = c_pass and c_ok
        c_rows.append(
            {
                "config": cfg_name,
                "nv": lin.nv,
                "n_patches": lin.n_patches,
                "n_sub_left": n_sub_L,
                "n_sub_right": n_sub_R,
                "min_eig_M": min_eig_M,
                "cond_M": cond_M,
                "sym_err_M": sym_err_M,
                "max_depth_mm": float(np.max(lin.patch_depths_m) * 1000.0),
                "c_patch_full": lin.c_patch_full,
                "pass": c_ok,
            }
        )

        # D: Independent central finite difference via mj_integratePos, true point velocity, and COM wrench mapping
        J_fd = compute_central_fd_jacobian_z(model, qp, eps=1e-6)
        fd_max_err = float(np.max(np.abs(lin.J_z - J_fd)))

        v_true_z = compute_true_patch_z_velocities(model, data, lin)
        v_jac_z = lin.J_z @ lin.qvel
        vel_max_err = float(np.max(np.abs(v_jac_z - v_true_z)))

        rand_fz = rng.uniform(-120.0, 250.0, size=16)
        com_map_err, _, _ = check_com_wrench_mapping(model, data, lin, rand_fz)

        d_ok = fd_max_err < 1e-7 and vel_max_err < 1e-12 and com_map_err < 1e-12
        d_pass = d_pass and d_ok
        d_rows.append(
            {
                "config": cfg_name,
                "fd_jacobian_max_err": fd_max_err,
                "point_vel_vs_Jv_max_err_mps": vel_max_err,
                "com_wrench_map_max_err": com_map_err,
                "pass": d_ok,
            }
        )

    exp_c = sanitize_json_value({"pass": c_pass, "n_configs": len(c_rows), "rows": c_rows})
    exp_d = sanitize_json_value(
        {
            "pass": d_pass,
            "n_configs": len(d_rows),
            "max_fd_err": max(r["fd_jacobian_max_err"] for r in d_rows),
            "max_vel_err_mps": max(r["point_vel_vs_Jv_max_err_mps"] for r in d_rows),
            "max_com_map_err": max(r["com_wrench_map_max_err"] for r in d_rows),
            "rows": d_rows,
        }
    )
    return exp_c, exp_d


def run_m36_exp_e_and_f(dt_ms_list: Sequence[float] = DEFAULT_DT_MS) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """E (5 contact patterns: 4 submerged + no_contact, bidirectional cross-foot coupling) and F."""
    if len(dt_ms_list) == 0:
        raise ValueError("dt_ms_list must be non-empty")
    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    data = mujoco.MjData(model)
    configs = _make_g1_test_configs(model, meta)

    e_rows: List[Dict[str, Any]] = []
    f_rows: List[Dict[str, Any]] = []
    e_pass = True
    f_pass = True
    rng = np.random.default_rng(20261226)
    dq_virtual = rng.standard_normal(model.nv)

    for cfg_name, (qp, qv) in configs.items():
        lin = extract_g1_linearization(model, data, qp, qv)
        Q_zero = np.zeros(lin.nv, dtype=np.float64)
        # Non-zero Q_other (gravity/Coriolis bias -qfrc_bias) to also test loaded momentum closure
        Q_bias = -data.qfrc_bias.copy().astype(np.float64)

        for h_ms in dt_ms_list:
            h_s = h_ms * 1e-3

            # Pure viscous step (Q_other = 0)
            res_pure = solve_whole_body_viscous_step(lin.M, lin.qvel, h_s, lin.J_z, lin.c, Q_zero)
            # Independent reference solve via numpy.linalg.solve
            A_ref = lin.M + h_s * (lin.J_z.T @ np.diag(lin.c) @ lin.J_z)
            v1_ref = np.linalg.solve(A_ref, lin.M @ lin.qvel)
            ref_diff = float(np.max(np.abs(res_pure.v1 - v1_ref)))

            # Loaded step (Q_other = -qfrc_bias)
            res_load = solve_whole_body_viscous_step(lin.M, lin.qvel, h_s, lin.J_z, lin.c, Q_bias)

            # Virtual work identity: f_visc @ (J dq) == Q_visc @ dq
            vw_patch = float(res_pure.patch_force_visc @ (lin.J_z @ dq_virtual))
            vw_gen = float(res_pure.Q_visc @ dq_virtual)
            vw_err = abs(vw_patch - vw_gen)

            # Cross-foot inertial response check (specifically meaningful for left_only & partial_mixed)
            res_nomud = solve_whole_body_viscous_step(lin.M, lin.qvel, h_s, lin.J_z, np.zeros_like(lin.c), Q_bias)
            dv_L_z = float(np.max(np.abs((lin.J_z[:8] @ (res_load.v1 - res_nomud.v1)))))
            dv_R_z = float(np.max(np.abs((lin.J_z[8:] @ (res_load.v1 - res_nomud.v1)))))

            e_ok = (
                ref_diff < 1e-12
                and res_pure.normalized_linear_residual < 1e-9
                and res_load.normalized_linear_residual < 1e-9
            )
            if cfg_name == "left_only":
                # Damping on left foot ONLY (8/0) must induce non-zero inertial velocity change on airborne right foot
                e_ok = e_ok and (int(np.sum(lin.submerged_mask[:8])) == 8) and (int(np.sum(lin.submerged_mask[8:])) == 0) and (dv_R_z > 1e-6)
            if cfg_name == "right_only":
                # Damping on right foot ONLY (0/8) must induce non-zero inertial velocity change on airborne left foot
                e_ok = e_ok and (int(np.sum(lin.submerged_mask[:8])) == 0) and (int(np.sum(lin.submerged_mask[8:])) == 8) and (dv_L_z > 1e-6)
            if cfg_name == "dual_full":
                e_ok = e_ok and (int(np.sum(lin.submerged_mask[:8])) == 8) and (int(np.sum(lin.submerged_mask[8:])) == 8)
            if cfg_name == "partial_mixed":
                e_ok = e_ok and (0 < int(np.sum(lin.submerged_mask[:8])) < 8) and (0 < int(np.sum(lin.submerged_mask[8:])) < 8)
            if cfg_name == "no_contact":
                e_ok = e_ok and (int(np.sum(lin.submerged_mask)) == 0) and (dv_L_z == 0.0) and (dv_R_z == 0.0) and (float(np.max(np.abs(res_pure.Q_visc))) == 0.0)
            e_pass = e_pass and e_ok

            e_rows.append(
                {
                    "config": cfg_name,
                    "dt_ms": h_ms,
                    "n_sub_left": int(np.sum(lin.submerged_mask[:8])),
                    "n_sub_right": int(np.sum(lin.submerged_mask[8:])),
                    "ref_v1_max_diff": ref_diff,
                    "left_foot_dvz_vs_nomud_mps": dv_L_z,
                    "right_foot_dvz_vs_nomud_mps": dv_R_z,
                    "sum_fz_visc_pure_N": float(np.sum(res_pure.patch_force_visc)),
                    "sum_fz_visc_load_N": float(np.sum(res_load.patch_force_visc)),
                    "norm_lin_res_pure": res_pure.normalized_linear_residual,
                    "norm_lin_res_load": res_load.normalized_linear_residual,
                    "pass": e_ok,
                }
            )

            non_inc_ok = res_pure.delta_kinetic_energy_J <= 1e-12 and res_pure.viscous_dissipation_energy_J >= -1e-15
            f_ok = (
                res_pure.momentum_residual_norm < 1e-11
                and res_load.momentum_residual_norm < 1e-10
                and vw_err < 1e-11
                and non_inc_ok
                and res_pure.normalized_linear_residual < 1e-9
                and res_load.normalized_linear_residual < 1e-9
            )
            f_pass = f_pass and f_ok
            f_rows.append(
                {
                    "config": cfg_name,
                    "dt_ms": h_ms,
                    "mom_res_pure": res_pure.momentum_residual_norm,
                    "mom_res_load": res_load.momentum_residual_norm,
                    "virtual_work_err": vw_err,
                    "delta_ke_pure_J": res_pure.delta_kinetic_energy_J,
                    "dissipation_pure_J": res_pure.viscous_dissipation_energy_J,
                    "delta_ke_load_J": res_load.delta_kinetic_energy_J,
                    "norm_lin_res_pure": res_pure.normalized_linear_residual,
                    "norm_lin_res_load": res_load.normalized_linear_residual,
                    "pass": f_ok,
                }
            )

    # F: Invalid input rejection checks
    M_ok = np.eye(3)
    v_ok = np.zeros(3)
    J_ok = np.ones((2, 3))
    c_ok = np.array([10.0, 20.0])
    Q_ok = np.zeros(3)
    invalid_cases = [
        ("bad_M_shape", lambda: solve_whole_body_viscous_step(np.eye(2), v_ok, 1e-3, J_ok, c_ok, Q_ok)),
        ("non_finite_v", lambda: solve_whole_body_viscous_step(M_ok, np.array([0.0, np.nan, 0.0]), 1e-3, J_ok, c_ok, Q_ok)),
        ("negative_c", lambda: solve_whole_body_viscous_step(M_ok, v_ok, 1e-3, J_ok, np.array([10.0, -1.0]), Q_ok)),
        ("zero_h", lambda: solve_whole_body_viscous_step(M_ok, v_ok, 0.0, J_ok, c_ok, Q_ok)),
        ("negative_h", lambda: solve_whole_body_viscous_step(M_ok, v_ok, -1e-3, J_ok, c_ok, Q_ok)),
        ("non_symmetric_M", lambda: solve_whole_body_viscous_step(np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), v_ok, 1e-3, J_ok, c_ok, Q_ok)),
        ("non_spd_M", lambda: solve_whole_body_viscous_step(np.diag([1.0, -0.5, 1.0]), v_ok, 1e-3, J_ok, c_ok, Q_ok)),
        ("singular_M", lambda: solve_whole_body_viscous_step(np.diag([1.0, 0.0, 1.0]), v_ok, 1e-3, J_ok, c_ok, Q_ok)),
        ("bad_J_cols", lambda: solve_whole_body_viscous_step(M_ok, v_ok, 1e-3, np.ones((2, 4)), c_ok, Q_ok)),
        ("overflow_J_1e200", lambda: solve_whole_body_viscous_step(np.array([[1.0]]), np.array([1.0]), 0.005, np.array([[1e200]]), np.array([2.0]), np.array([0.0]))),
    ]
    invalid_checks = []
    for name, fn in invalid_cases:
        rejected = False
        err_msg = ""
        try:
            fn()
        except ValueError as exc:
            rejected = True
            err_msg = str(exc)
        f_pass = f_pass and rejected
        invalid_checks.append({"case": name, "rejected": rejected, "error": err_msg})

    # Counterexample: with Q_other != 0, kinetic energy CAN increase (external work > viscous dissipation)
    ce_res = solve_whole_body_viscous_step(
        M=np.array([[1.0]]), v=np.array([0.0]), h=0.005, J=np.array([[1.0]]), c=np.array([10.0]), Q_other=np.array([100.0])
    )
    counterexamples = {
        "external_work_increases_ke": {
            "description": "With Q_other=100 N from rest, delta_KE > 0 despite positive viscous dissipation.",
            "delta_ke_J": ce_res.delta_kinetic_energy_J,
            "dissipation_J": ce_res.viscous_dissipation_energy_J,
            "ke_increased": ce_res.delta_kinetic_energy_J > 0.0,
        }
    }

    exp_e = sanitize_json_value(
        {
            "pass": e_pass,
            "n_cases": len(e_rows),
            "max_ref_v1_diff": max(r["ref_v1_max_diff"] for r in e_rows),
            "left_only_5ms_right_foot_dvz_mps": next(
                (r["right_foot_dvz_vs_nomud_mps"] for r in e_rows if r["config"] == "left_only" and r["dt_ms"] == 5.0),
                None,
            ),
            "right_only_5ms_left_foot_dvz_mps": next(
                (r["left_foot_dvz_vs_nomud_mps"] for r in e_rows if r["config"] == "right_only" and r["dt_ms"] == 5.0),
                None,
            ),
            "rows": e_rows,
        }
    )
    exp_f = sanitize_json_value(
        {
            "pass": f_pass,
            "n_cases": len(f_rows),
            "max_mom_res_pure": max(r["mom_res_pure"] for r in f_rows),
            "max_mom_res_load": max(r["mom_res_load"] for r in f_rows),
            "max_virtual_work_err": max(r["virtual_work_err"] for r in f_rows),
            "max_norm_lin_res": max(max(r["norm_lin_res_pure"], r["norm_lin_res_load"]) for r in f_rows),
            "invalid_input_checks": invalid_checks,
            "counterexamples": counterexamples,
            "rows": f_rows,
        }
    )
    return exp_e, exp_f
