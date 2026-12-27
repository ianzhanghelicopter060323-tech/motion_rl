"""M3.8 R3 Standalone Part C Real-Trajectory Frozen-Step Dimensionality Reduction Verification.

Replays `G_pullout_reentry` (WB, dt=0.625 ms, 0.80 s, 1280 steps) and captures real frozen
single-step inputs `(A0, J_z, E_2, J_6, c, v_free)` directly from the live simulation state
and consistent `data_pred` predictor across >= 20 representative frames covering:
  - airborne (0 active patches),
  - initial landing & partial/full contact transitions,
  - pullout / suction unloading,
  - full airborne after pullout,
  - reentry impact & reload,
  - active joint-limit frames around step 1254..1279 (including step 1262).

Compares Direct43, Woodbury16, Foot6D (rigid-body), and Algebraic SVD6D on each identical
frozen step without touching any R1/R2 files or results.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Set

import mujoco
import numpy as np
import torch

from mud_GPU_env.batched_d4a import BatchedScalarMudChannel
from mud_GPU_env.batched_foot import quat_wxyz_to_rotmat
from mud_GPU_env.params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL, UnresolvedAssumptions
from mud_CPU_env.exp_d_mujoco import DEFAULT_META_PATH, DEFAULT_XML_PATH, _read_foot_state_world
from mud_CPU_env.m36_mujoco_extract import build_sole_local_points, extract_g1_linearization
from mud_CPU_env.m36_solver import solve_whole_body_viscous_step
from mud_CPU_env.m37_coupling import (
    _assemble_foot_wrenches_world,
    _build_implicitfast_damping_diag,
    _compute_tangential_patch_forces,
)
from mud_CPU_env.m37_experiments import _init_default_standing, _pelvis_pullout_reentry_wrench
from mud_CPU_env.m38_part_c import (
    _evaluate_solution_metrics,
    extract_foot6d_factors,
    solve_algebraic_svd_6d,
    solve_direct_43,
    solve_foot6d_rigid,
    solve_woodbury_16,
)
from mud_CPU_env.metrics import sanitize_json_value


def run_m38_c_real_trajectory_replay(
    out_dir: Path,
    dt_ms: float = 0.625,
    duration_s: float = 0.80,
) -> Dict[str, Any]:
    """Replay G_pullout_reentry WB 0.625 ms and compare 43/16/6D solvers on >=20 real trajectory frames."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    dt_s = dt_ms * 1e-3
    n_steps = int(round(duration_s / dt_s))

    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    model.opt.timestep = dt_s
    data = mujoco.MjData(model)
    data_pred = mujoco.MjData(model)

    isaac_to_mj = np.asarray(meta["isaac_to_mj"], dtype=np.int64)
    lower_ids = np.asarray(meta["lower_limb_gain_ids_isaac"], dtype=np.int64)
    q_def_isaac = np.asarray(meta["default_joint_pos_isaac"], dtype=np.float64)
    base_kp_isaac = np.asarray(meta["base_kp_isaac"], dtype=np.float64)
    base_kd_isaac = np.asarray(meta["base_kd_isaac"], dtype=np.float64)

    left_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"))
    right_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"))
    pelvis_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"))

    _init_default_standing(model, data, meta, pitch_rad=0.0)
    for i_isaac, i_mj in enumerate(isaac_to_mj):
        data.ctrl[int(i_mj)] = q_def_isaac[i_isaac]
    for i_isaac in lower_ids:
        i_mj = int(isaac_to_mj[int(i_isaac)])
        model.actuator_gainprm[i_mj, 0] = base_kp_isaac[int(i_isaac)]
        model.actuator_biasprm[i_mj, 1] = -base_kp_isaac[int(i_isaac)]
        model.actuator_biasprm[i_mj, 2] = -base_kd_isaac[int(i_isaac)]

    kd_dof = _build_implicitfast_damping_diag(model)
    A_pd_extra = dt_s * np.diag(kd_dof)
    sole = G1SoleGeometry()
    pts_local, dA = build_sole_local_points(sole, nx=4, ny=2)
    params = TABLE_S1_VERTICAL[25]
    assumptions = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)
    mud_cfg = BatchedMudFootConfig(
        params=params, assumptions=assumptions, use_viscous_implicit_06kg=False,
        tangential_control_enabled=True, suction_enabled=True, hard_bottom_z_m=None, mud_surface_z=0.0,
    )
    channels = BatchedScalarMudChannel((1, 2, 8), params, assumptions, sigma_Y_mode="table", device="cpu", dtype=torch.float64)
    channels.reset()
    prev_d = torch.zeros((1, 2, 8), dtype=torch.float64)
    prev_u = torch.zeros((1, 2, 8), dtype=torch.float64)
    c_patch_full = float(dA * params.eta_inf / assumptions.Lc)

    # Fixed anchor frames covering every physical phase + dynamic contact transitions
    anchor_steps: Set[int] = {
        50,    # pre-touchdown airborne
        96, 97, 98, 100, 104, 112, 120,  # initial landing & peak impact
        200, 320,  # steady bearing / push
        520, 620, 700, 715, 718, 720,  # pullout & liftoff transition
        780, 840,  # full airborne after pullout
        894, 895, 896, 900, 910, 940,  # reentry touchdown & peak
        1100, 1200,  # post-reentry bearing
        1253, 1254, 1256, 1261, 1262, 1263, 1275, 1279,  # active ankle limit region
    }

    rows: List[Dict[str, Any]] = []
    prev_n_active = -1

    with torch.inference_mode():
        for step in range(n_steps):
            t_now = step * dt_s
            pelvis_ext = _pelvis_pullout_reentry_wrench(t_now, 0.80)
            qpos0, qvel0, ctrl0, time0, qacc_ws0 = (
                data.qpos.copy(), data.qvel.copy(), data.ctrl.copy(), float(data.time), data.qacc_warmstart.copy()
            )

            fp0, fq0, fc0, flv0, fav0 = _read_foot_state_world(model, data, left_bid, right_bid)
            R0 = quat_wxyz_to_rotmat(torch.from_numpy(fq0)).numpy()
            patch_pos_w = np.zeros((16, 3), dtype=np.float64)
            patch_vel_w = np.zeros((16, 3), dtype=np.float64)
            for fi in range(2):
                sl = slice(fi * 8, (fi + 1) * 8)
                r_w = fp0[fi][None, :] + (pts_local @ R0[fi].T)
                arm = r_w - fc0[fi][None, :]
                patch_pos_w[sl] = r_w
                patch_vel_w[sl] = flv0[fi][None, :] + np.cross(fav0[fi][None, :], arm)

            d1_flat = np.maximum(0.0, -patch_pos_w[:, 2])
            u1_flat = -patch_vel_w[:, 2]
            d1_t = torch.from_numpy(d1_flat.reshape(1, 2, 8))
            u1_t = torch.from_numpy(u1_flat.reshape(1, 2, 8))
            ch_out = channels.step(
                prev_d, prev_u, d1_t, u1_t, dt_s,
                d_mid=0.5 * (prev_d + d1_t), u_mid=0.5 * (prev_u + u1_t), release_on_zero=True,
            )
            prev_d, prev_u = d1_t, u1_t
            in_mud_16 = (ch_out.in_contact & (d1_t > 0.0)).reshape(-1).numpy()
            n_active = int(np.sum(in_mud_16))
            sig_b_16 = ch_out.sigma_b.reshape(-1).numpy()
            q_thix_16 = channels.q.reshape(-1).numpy()
            sig_s_16 = np.where(in_mud_16, ch_out.sigma_s_gated.reshape(-1).numpy(), 0.0)
            f_n_nonvisc = np.where(in_mud_16, dA * (sig_b_16 + q_thix_16 + sig_s_16), 0.0)
            c_active_16 = np.where(in_mud_16, c_patch_full, 0.0)

            contact_changed = (prev_n_active >= 0) and (n_active != prev_n_active)
            should_sample = (step in anchor_steps) or contact_changed
            prev_n_active = n_active

            # Compute WB step normally and capture exact converged (A0, J_z, E_2, J_6, c, v_free)
            v_free_captured = None
            lin_captured = None
            E2_captured = None
            J6_captured = None

            if not np.any(in_mud_16):
                F_tot = np.zeros((2, 3), dtype=np.float64)
                tau_tot = np.zeros((2, 3), dtype=np.float64)
                if should_sample:
                    lin_captured = extract_g1_linearization(model, data, mud_surface_z=0.0)
                    E2_captured, J6_captured = extract_foot6d_factors(
                        model, data, lin_captured.left_bid, lin_captured.right_bid,
                        lin_captured.patch_pos_w, lin_captured.foot_com_pos_w,
                    )
                    data_pred.qpos[:] = qpos0
                    data_pred.qvel[:] = qvel0
                    data_pred.ctrl[:] = ctrl0
                    data_pred.time = time0
                    data_pred.qacc_warmstart[:] = qacc_ws0
                    data_pred.xfrc_applied[:] = 0.0
                    data_pred.xfrc_applied[pelvis_bid] = pelvis_ext
                    mujoco.mj_step(model, data_pred)
                    v_free_captured = data_pred.qvel.copy()
            else:
                lin = extract_g1_linearization(model, data, mud_surface_z=0.0)
                M_eff = lin.M + A_pd_extra
                f_tan_est = _compute_tangential_patch_forces(patch_vel_w[:, :2], d1_flat, f_n_nonvisc, dA, mud_cfg)
                wb_res = None
                v_free_last = None
                for _ in range(10):
                    F_nv, tau_nv = _assemble_foot_wrenches_world(f_tan_est, f_n_nonvisc, patch_pos_w, fc0)
                    data_pred.qpos[:] = qpos0
                    data_pred.qvel[:] = qvel0
                    data_pred.ctrl[:] = ctrl0
                    data_pred.time = time0
                    data_pred.qacc_warmstart[:] = qacc_ws0
                    data_pred.xfrc_applied[:] = 0.0
                    data_pred.xfrc_applied[pelvis_bid] = pelvis_ext
                    data_pred.xfrc_applied[left_bid, :3] = F_nv[0]
                    data_pred.xfrc_applied[left_bid, 3:6] = tau_nv[0]
                    data_pred.xfrc_applied[right_bid, :3] = F_nv[1]
                    data_pred.xfrc_applied[right_bid, 3:6] = tau_nv[1]
                    mujoco.mj_step(model, data_pred)
                    v_free_last = data_pred.qvel.copy()
                    Q_other = (M_eff @ v_free_last - lin.M @ lin.qvel) / dt_s
                    wb_res = solve_whole_body_viscous_step(
                        lin.M, lin.qvel, dt_s, lin.J_z, c_active_16, Q_other, A_pd_extra
                    )
                    f_tan_new = _compute_tangential_patch_forces(
                        patch_vel_w[:, :2], d1_flat, f_n_nonvisc + wb_res.patch_force_visc, dA, mud_cfg
                    )
                    if float(np.max(np.abs(f_tan_new - f_tan_est))) <= 1e-4:
                        f_tan_est = f_tan_new
                        break
                    f_tan_est = f_tan_new
                assert wb_res is not None and v_free_last is not None
                F_tot, tau_tot = _assemble_foot_wrenches_world(
                    f_tan_est, f_n_nonvisc + wb_res.patch_force_visc, patch_pos_w, fc0
                )
                if should_sample:
                    lin_captured = lin
                    E2_captured, J6_captured = extract_foot6d_factors(
                        model, data, lin.left_bid, lin.right_bid, lin.patch_pos_w, lin.foot_com_pos_w
                    )
                    v_free_captured = v_free_last

            # Advance real simulation ONCE
            data.xfrc_applied[:] = 0.0
            data.xfrc_applied[pelvis_bid] = pelvis_ext
            data.xfrc_applied[left_bid, :3] = F_tot[0]
            data.xfrc_applied[left_bid, 3:6] = tau_tot[0]
            data.xfrc_applied[right_bid, :3] = F_tot[1]
            data.xfrc_applied[right_bid, 3:6] = tau_tot[1]
            mujoco.mj_step(model, data)
            nefc_real = int(data.nefc)

            if should_sample and lin_captured is not None and E2_captured is not None and J6_captured is not None and v_free_captured is not None:
                A0 = 0.5 * ((lin_captured.M + A_pd_extra) + (lin_captured.M + A_pd_extra).T)
                J_recon = np.vstack([E2_captured[0] @ J6_captured[:3, :], E2_captured[1] @ J6_captured[3:, :]])
                ej_err = float(np.max(np.abs(J_recon - lin_captured.J_z)))

                v_d43, t_d43 = solve_direct_43(A0, lin_captured.J_z, c_active_16, dt_s, v_free_captured)
                v_w16, t_w16 = solve_woodbury_16(A0, lin_captured.J_z, c_active_16, dt_s, v_free_captured)
                v_f6, r_f6, t_f6 = solve_foot6d_rigid(A0, E2_captured, J6_captured, c_active_16, dt_s, v_free_captured)
                v_s6, r_s6, t_s6 = solve_algebraic_svd_6d(A0, lin_captured.J_z, c_active_16, dt_s, v_free_captured)

                m_d43 = _evaluate_solution_metrics(A0, lin_captured.J_z, c_active_16, dt_s, v_free_captured, v_d43, v_d43)
                m_w16 = _evaluate_solution_metrics(A0, lin_captured.J_z, c_active_16, dt_s, v_free_captured, v_d43, v_w16)
                m_f6 = _evaluate_solution_metrics(A0, lin_captured.J_z, c_active_16, dt_s, v_free_captured, v_d43, v_f6)
                m_s6 = _evaluate_solution_metrics(A0, lin_captured.J_z, c_active_16, dt_s, v_free_captured, v_d43, v_s6)

                if nefc_real > 0:
                    phase_lbl = "active_joint_limit"
                elif n_active == 0:
                    phase_lbl = "airborne"
                elif n_active < 16:
                    phase_lbl = "partial_contact_transition"
                elif t_now < 0.25:
                    phase_lbl = "initial_landing_bearing"
                elif t_now < 0.55:
                    phase_lbl = "pullout_unloading"
                else:
                    phase_lbl = "reentry_bearing"

                rows.append(
                    {
                        "step": step,
                        "t_start_s": t_now,
                        "phase_label": phase_lbl,
                        "n_active_patches": n_active,
                        "nefc_real": nefc_real,
                        "rank_foot6d": r_f6,
                        "rank_svd6d": r_s6,
                        "E_J_factor_err": ej_err,
                        "d43_norm_res": m_d43["norm_lin_res"],
                        "w16_norm_res": m_w16["norm_lin_res"],
                        "w16_v1_max_err": m_w16["v1_max_err"],
                        "w16_f_max_err_N": m_w16["patch_f_max_err_N"],
                        "f6_norm_res": m_f6["norm_lin_res"],
                        "f6_v1_max_err": m_f6["v1_max_err"],
                        "f6_f_max_err_N": m_f6["patch_f_max_err_N"],
                        "f6_Q_max_err": m_f6["Q_visc_max_err"],
                        "f6_vw_err": m_f6["virtual_work_abs_err"],
                        "f6_diss_err_W": m_f6["dissipation_abs_err_W"],
                        "s6_norm_res": m_s6["norm_lin_res"],
                        "s6_v1_max_err": m_s6["v1_max_err"],
                        "d43_total_us": t_d43["total_us"],
                        "w16_total_us": t_w16["total_us"],
                        "f6_total_us": t_f6["total_us"],
                        "s6_total_us": t_s6["total_us"],
                    }
                )

            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_comVel(model, data)
            mujoco.mj_subtreeVel(model, data)

    csv_path = out_dir / "part_c_real_trajectory_frames.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def _max(k: str) -> float:
        return float(max(float(r[k]) for r in rows))

    def _med(k: str) -> float:
        return float(np.median([float(r[k]) for r in rows]))

    summary = sanitize_json_value(
        {
            "case": "G_pullout_reentry_WB_0p625ms",
            "n_sampled_frames": len(rows),
            "n_airborne_frames": sum(1 for r in rows if r["n_active_patches"] == 0),
            "n_partial_contact_frames": sum(1 for r in rows if 0 < r["n_active_patches"] < 16),
            "n_full_contact_frames": sum(1 for r in rows if r["n_active_patches"] == 16),
            "n_active_limit_frames": sum(1 for r in rows if r["nefc_real"] > 0),
            "max_E_J_factor_err": _max("E_J_factor_err"),
            "max_d43_norm_res": _max("d43_norm_res"),
            "max_w16_norm_res": _max("w16_norm_res"),
            "max_w16_v1_err": _max("w16_v1_max_err"),
            "max_w16_f_err_N": _max("w16_f_max_err_N"),
            "max_f6_norm_res": _max("f6_norm_res"),
            "max_f6_v1_err": _max("f6_v1_max_err"),
            "max_f6_f_err_N": _max("f6_f_max_err_N"),
            "max_f6_Q_err": _max("f6_Q_max_err"),
            "max_f6_vw_err": _max("f6_vw_err"),
            "max_f6_diss_err_W": _max("f6_diss_err_W"),
            "max_s6_norm_res": _max("s6_norm_res"),
            "max_s6_v1_err": _max("s6_v1_max_err"),
            "median_us": {
                "direct43": _med("d43_total_us"),
                "woodbury16": _med("w16_total_us"),
                "foot6d": _med("f6_total_us"),
                "svd6d": _med("s6_total_us"),
            },
            "all_below_1e9_residual": bool(
                _max("d43_norm_res") < 1e-9
                and _max("w16_norm_res") < 1e-9
                and _max("f6_norm_res") < 1e-9
                and _max("s6_norm_res") < 1e-9
            ),
            "csv_path": str(csv_path),
        }
    )
    (out_dir / "part_c_real_trajectory_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="M3.8 R3 Part C real-trajectory frozen-step comparison")
    parser.add_argument("--out-dir", type=str, default="runs/g1_mud/m38_ef62ad/r03", help="Output directory")
    args = parser.parse_args()
    res = run_m38_c_real_trajectory_replay(Path(args.out_dir))
    print(
        f"[M3.8 C-R3] Sampled {res['n_sampled_frames']} real trajectory frames "
        f"(air={res['n_airborne_frames']}, partial={res['n_partial_contact_frames']}, "
        f"full={res['n_full_contact_frames']}, limit={res['n_active_limit_frames']}), "
        f"max_f6_res={res['max_f6_norm_res']:.3e}, max_f6_v1_err={res['max_f6_v1_err']:.3e}, "
        f"max_f6_f_err_N={res['max_f6_f_err_N']:.3e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
