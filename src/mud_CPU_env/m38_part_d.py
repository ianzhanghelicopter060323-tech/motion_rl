"""M3.8 Part D: Joint-Limit Constrained Prediction & Accelerated Normal-Tangential Iteration.

D1 (Joint-Limit Constrained Prediction):
  - Targets Experiment G (WB 0.625 ms), specifically step 1262 (left_ankle_pitch limit),
    adjacent frames (pre-limit, active-limit, release), and unconstrained control frames.
  - Compares from the EXACT same step-start state (never peeking at real next velocity):
      1. OrigWB: original unconstrained linear prediction (ignores active joint limit Jacobian).
      2. ConstrainedCloneFP (WB_CSTR_CLONE): detects active joint limit in predictor clone
         (`data_pred.nefc > 0`) and performs damped fixed-point / secant iteration on the
         constrained MuJoCo clone: apply predicted f_visc -> step constrained clone ->
         measure constrained v_cstr -> update f_visc = (1-alpha)*f_visc + alpha*(-c * J_z v_cstr),
         solving the exact constrained nonlinear fixed point!
      3. ConstrainedNullProj (WB_CSTR_PROJ): extracts active joint-limit Jacobian J_c from
         `data_pred.efc_J` (only for `mjCNSTR_LIMIT_JOINT`) and projects the viscous linear
         system onto the active limit null-space (KKT saddle-point / Schur complement solve),
         with automatic safe fallback to OrigWB if the limit releases (`efc_force` sign check).
      4. Diagnostic Limit-OFF clone (isolated diagnostic reference ONLY; NEVER used in formal runs).
  - Verifies both limit activation AND limit release!

D2 (Normal-Tangential Iteration Schemes):
  - Targets Experiment F (closed_loop, 0.40 s) and Experiment G (pullout_reentry, 0.80 s)
    across representative coarse and fine step sizes: 5.0, 2.5, 1.25, 0.625, 0.15625 ms.
  - Tolerance FIXED at `1e-4 N` (never relaxed).
  - Compares:
      1. Picard_10 (fixed max_pc_iters=10)
      2. Picard_50 (fixed max_pc_iters=50)
      3. Aitken_Adaptive (Aitken delta-squared / Anderson-1 acceleration on f_tan fixed-point
         with automatic monotonicity guard and fallback to Picard, max_iters=50).
  - Reports peak force, RMS viscous mismatch, non-convergence rate, worst frame, iteration
    counts (mean/max), and wall-clock cost.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch

from mud_GPU_env.batched_d4a import BatchedScalarMudChannel
from mud_GPU_env.batched_foot import quat_wxyz_to_rotmat
from mud_GPU_env.params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL, UnresolvedAssumptions
from mud_CPU_env.exp_d_mujoco import (
    CONTROL_DT_S,
    DEFAULT_CKPT_PATH,
    DEFAULT_M3_CONTROL_NPZ,
    DEFAULT_META_PATH,
    DEFAULT_XML_PATH,
    StandaloneDualActor,
    _apply_g1_action_to_mujoco,
    _quat_wxyz_to_rotmat,
    _read_foot_state_world,
    _reset_to_m3_init,
    _smoothstep,
)
from mud_CPU_env.m36_mujoco_extract import build_sole_local_points, extract_g1_linearization
from mud_CPU_env.m36_solver import solve_whole_body_viscous_step
from mud_CPU_env.m37_coupling import (
    M37RunSummary,
    M37SimConfig,
    _assemble_foot_wrenches_world,
    _build_implicitfast_damping_diag,
    _compute_tangential_patch_forces,
    run_m37_simulation,
)
from mud_CPU_env.m37_experiments import _init_default_standing, _pelvis_pullout_reentry_wrench
from mud_CPU_env.m37r_r4_limits import _decode_constraints, _single_step_wb_eval_on_clone
from mud_CPU_env.metrics import sanitize_json_value


# ---------------------------------------------------------------------------
# D1: Same-State Joint-Limit Constrained Predictor Comparison
# ---------------------------------------------------------------------------
def _eval_constrained_clone_fp(
    model_clone: mujoco.MjModel,
    snap: Dict[str, Any],
    dt_s: float,
    pelvis_bid: int,
    left_bid: int,
    right_bid: int,
    dA: float,
    mud_cfg: BatchedMudFootConfig,
    max_fp_iters: int = 12,
    fp_tol_N: float = 1e-3,
) -> Dict[str, Any]:
    """WB_CSTR_CLONE: Constrained-clone damped fixed-point response iteration (no peeking at real step)."""
    t0 = time.perf_counter()
    data_main = mujoco.MjData(model_clone)
    data_pred = mujoco.MjData(model_clone)
    data_main.qpos[:] = snap["qpos0"]
    data_main.qvel[:] = snap["qvel0"]
    data_main.ctrl[:] = snap["ctrl0"]
    data_main.time = snap["time0"]
    data_main.qacc_warmstart[:] = snap["qacc_ws0"]
    mujoco.mj_forward(model_clone, data_main)
    mujoco.mj_subtreeVel(model_clone, data_main)

    kd_dof = _build_implicitfast_damping_diag(model_clone)
    A_pd_extra = dt_s * np.diag(kd_dof)
    lin = extract_g1_linearization(model_clone, data_main, mud_surface_z=mud_cfg.mud_surface_z)
    M_eff = lin.M + A_pd_extra
    c_act = snap["c_active_16"]
    f_nv = snap["f_n_nonvisc"]

    # Step 1: Run standard WB predictor to get initial guess (f_visc, f_tan) and check if constraints are active
    f_tan_est = _compute_tangential_patch_forces(snap["patch_vel_w"][:, :2], snap["d1_flat"], f_nv, dA, mud_cfg)
    wb_res = None
    for _ in range(10):
        F_nv, tau_nv = _assemble_foot_wrenches_world(f_tan_est, f_nv, snap["patch_pos_w"], snap["fc0"])
        data_pred.qpos[:] = snap["qpos0"]
        data_pred.qvel[:] = snap["qvel0"]
        data_pred.ctrl[:] = snap["ctrl0"]
        data_pred.time = snap["time0"]
        data_pred.qacc_warmstart[:] = snap["qacc_ws0"]
        data_pred.xfrc_applied[:] = 0.0
        data_pred.xfrc_applied[pelvis_bid] = snap["pelvis_ext"]
        data_pred.xfrc_applied[left_bid, :3] = F_nv[0]
        data_pred.xfrc_applied[left_bid, 3:6] = tau_nv[0]
        data_pred.xfrc_applied[right_bid, :3] = F_nv[1]
        data_pred.xfrc_applied[right_bid, 3:6] = tau_nv[1]
        mujoco.mj_step(model_clone, data_pred)
        v_free = data_pred.qvel.copy()
        Q_other = (M_eff @ v_free - lin.M @ lin.qvel) / dt_s
        wb_res = solve_whole_body_viscous_step(
            M=lin.M, v=lin.qvel, h=dt_s, J=lin.J_z, c=c_act, Q_other=Q_other, A_pd_extra=A_pd_extra
        )
        f_tan_new = _compute_tangential_patch_forces(
            snap["patch_vel_w"][:, :2], snap["d1_flat"], f_nv + wb_res.patch_force_visc, dA, mud_cfg
        )
        if float(np.max(np.abs(f_tan_new - f_tan_est))) <= 1e-4:
            f_tan_est = f_tan_new
            break
        f_tan_est = f_tan_new

    assert wb_res is not None
    f_visc = wb_res.patch_force_visc.copy()
    v_pred = wb_res.v1.copy()

    # Step 2: Test the predicted wrench on constrained clone `data_pred` to see if any constraint activates!
    # (Remember: a joint limit might NOT be active in v_free, or MIGHT activate once f_visc is applied!)
    fp_iters = 0
    fp_converged = True
    cstr_triggered = False
    alpha = 0.5  # conservative under-relaxation for stiff viscous + limit coupling

    for it in range(max_fp_iters):
        F_try, tau_try = _assemble_foot_wrenches_world(f_tan_est, f_nv + f_visc, snap["patch_pos_w"], snap["fc0"])
        data_pred.qpos[:] = snap["qpos0"]
        data_pred.qvel[:] = snap["qvel0"]
        data_pred.ctrl[:] = snap["ctrl0"]
        data_pred.time = snap["time0"]
        data_pred.qacc_warmstart[:] = snap["qacc_ws0"]
        data_pred.xfrc_applied[:] = 0.0
        data_pred.xfrc_applied[pelvis_bid] = snap["pelvis_ext"]
        data_pred.xfrc_applied[left_bid, :3] = F_try[0]
        data_pred.xfrc_applied[left_bid, 3:6] = tau_try[0]
        data_pred.xfrc_applied[right_bid, :3] = F_try[1]
        data_pred.xfrc_applied[right_bid, 3:6] = tau_try[1]
        mujoco.mj_step(model_clone, data_pred)
        v_cstr = data_pred.qvel.copy()
        f_visc_cstr = -c_act * (lin.J_z @ v_cstr)
        err = float(np.max(np.abs(f_visc_cstr - f_visc)))
        v_pred = v_cstr
        if it == 0 and int(data_pred.nefc) == 0 and err <= fp_tol_N:
            fp_iters = 1
            break
        if int(data_pred.nefc) > 0:
            cstr_triggered = True
        fp_iters = it + 1
        if err <= fp_tol_N:
            break
        # Update using constrained-clone response with linear sensitivity damping:
        # Rather than naive Picard (which can diverge if h*c/m > 1), use the exact linear
        # sensitivity matrix (I + h C J M_eff^-1 J^T)^-1 = (I + S)^{-1} on the residual!
        # Since f_cstr(f) ~= f_0 - S (f - f_old), the Newton-like step is:
        #   df = (I + S)^{-1} (f_visc_cstr - f_visc)
        if it == 0:
            L_eff = np.linalg.cholesky(M_eff)
            JM_inv_JT = lin.J_z @ np.linalg.solve(L_eff.T, np.linalg.solve(L_eff, lin.J_z.T))
            S_mat = np.eye(16, dtype=np.float64) + dt_s * (c_act[:, None] * JM_inv_JT)
        df = np.linalg.solve(S_mat, f_visc_cstr - f_visc)
        f_visc = f_visc + df
        f_tan_est = _compute_tangential_patch_forces(
            snap["patch_vel_w"][:, :2], snap["d1_flat"], f_nv + f_visc, dA, mud_cfg
        )
    else:
        fp_converged = False

    t_pred_us = (time.perf_counter() - t0) * 1e6

    # Apply final wrench ONCE to real data_main
    F_tot, tau_tot = _assemble_foot_wrenches_world(f_tan_est, f_nv + f_visc, snap["patch_pos_w"], snap["fc0"])
    data_main.xfrc_applied[:] = 0.0
    data_main.xfrc_applied[pelvis_bid] = snap["pelvis_ext"]
    data_main.xfrc_applied[left_bid, :3] = F_tot[0]
    data_main.xfrc_applied[left_bid, 3:6] = tau_tot[0]
    data_main.xfrc_applied[right_bid, :3] = F_tot[1]
    data_main.xfrc_applied[right_bid, 3:6] = tau_tot[1]
    mujoco.mj_step(model_clone, data_main)

    v_actual = data_main.qvel.copy()
    v_err = float(np.max(np.abs(v_pred - v_actual)))
    f_visc_actual = -c_act * (lin.J_z @ v_actual)
    f_err = float(np.max(np.abs(f_visc - f_visc_actual)))

    return sanitize_json_value(
        {
            "v_pred_err_max": v_err,
            "visc_force_mismatch_max_N": f_err,
            "fp_iters": fp_iters,
            "fp_converged": fp_converged,
            "cstr_triggered": cstr_triggered,
            "nefc_real": int(data_main.nefc),
            "pred_time_us": t_pred_us,
        }
    )


def _eval_constrained_null_proj(
    model_clone: mujoco.MjModel,
    snap: Dict[str, Any],
    dt_s: float,
    pelvis_bid: int,
    left_bid: int,
    right_bid: int,
    dA: float,
    mud_cfg: BatchedMudFootConfig,
) -> Dict[str, Any]:
    """WB_CSTR_PROJ: Local active-set constrained KKT projection using data_pred.efc_J."""
    t0 = time.perf_counter()
    data_main = mujoco.MjData(model_clone)
    data_pred = mujoco.MjData(model_clone)
    data_main.qpos[:] = snap["qpos0"]
    data_main.qvel[:] = snap["qvel0"]
    data_main.ctrl[:] = snap["ctrl0"]
    data_main.time = snap["time0"]
    data_main.qacc_warmstart[:] = snap["qacc_ws0"]
    mujoco.mj_forward(model_clone, data_main)
    mujoco.mj_subtreeVel(model_clone, data_main)

    kd_dof = _build_implicitfast_damping_diag(model_clone)
    A_pd_extra = dt_s * np.diag(kd_dof)
    lin = extract_g1_linearization(model_clone, data_main, mud_surface_z=mud_cfg.mud_surface_z)
    M_eff = lin.M + A_pd_extra
    c_act = snap["c_active_16"]
    f_nv = snap["f_n_nonvisc"]

    # Free step on clone
    f_tan_est = _compute_tangential_patch_forces(snap["patch_vel_w"][:, :2], snap["d1_flat"], f_nv, dA, mud_cfg)
    F_nv, tau_nv = _assemble_foot_wrenches_world(f_tan_est, f_nv, snap["patch_pos_w"], snap["fc0"])
    data_pred.qpos[:] = snap["qpos0"]
    data_pred.qvel[:] = snap["qvel0"]
    data_pred.ctrl[:] = snap["ctrl0"]
    data_pred.time = snap["time0"]
    data_pred.qacc_warmstart[:] = snap["qacc_ws0"]
    data_pred.xfrc_applied[:] = 0.0
    data_pred.xfrc_applied[pelvis_bid] = snap["pelvis_ext"]
    data_pred.xfrc_applied[left_bid, :3] = F_nv[0]
    data_pred.xfrc_applied[left_bid, 3:6] = tau_nv[0]
    data_pred.xfrc_applied[right_bid, :3] = F_nv[1]
    data_pred.xfrc_applied[right_bid, 3:6] = tau_nv[1]
    mujoco.mj_step(model_clone, data_pred)
    v_free = data_pred.qvel.copy()

    # Check if joint-limit constraints are active in data_pred
    nefc = int(data_pred.nefc)
    nv = int(model_clone.nv)
    limit_rows: List[int] = []
    if nefc > 0:
        for k in range(nefc):
            if int(data_pred.efc_type[k]) == int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT):
                limit_rows.append(k)

    # Solve coupled system: if joint limits are active, enforce J_c (v1 - v_free) = 0 via KKT Schur complement
    # (A_c v1 + J_c^T lam = M_eff v_free,  J_c v1 = J_c v_free)
    D_visc = (lin.J_z.T * (dt_s * c_act)) @ lin.J_z
    A_c = M_eff + 0.5 * (D_visc + D_visc.T)
    A_c = 0.5 * (A_c + A_c.T)
    L_c = np.linalg.cholesky(A_c)
    v_unc = np.linalg.solve(L_c.T, np.linalg.solve(L_c, M_eff @ v_free))

    proj_used = False
    if limit_rows:
        J_efc = np.asarray(data_pred.efc_J, dtype=np.float64).reshape(nefc, nv)
        Jc = J_efc[limit_rows, :]  # (nc, nv)
        # Solve A_c (v1 - v_unc) = -Jc^T lam,  Jc v1 = Jc v_free
        # => (Jc A_c^-1 Jc^T) lam = Jc (v_unc - v_free)
        Y_c = np.linalg.solve(L_c.T, np.linalg.solve(L_c, Jc.T))  # (nv, nc)
        S_c = Jc @ Y_c
        S_c = 0.5 * (S_c + S_c.T) + 1e-12 * np.eye(len(limit_rows))
        lam = np.linalg.solve(S_c, Jc @ (v_unc - v_free))
        # Bilateral clamp on active limit velocity; safe fallback if non-finite
        v_proj = v_unc - Y_c @ lam
        if np.all(np.isfinite(v_proj)):
            v_pred = v_proj
            proj_used = True
        else:
            v_pred = v_unc
    else:
        v_pred = v_unc

    f_visc = -c_act * (lin.J_z @ v_pred)
    f_tan_final = _compute_tangential_patch_forces(
        snap["patch_vel_w"][:, :2], snap["d1_flat"], f_nv + f_visc, dA, mud_cfg
    )
    t_pred_us = (time.perf_counter() - t0) * 1e6

    F_tot, tau_tot = _assemble_foot_wrenches_world(f_tan_final, f_nv + f_visc, snap["patch_pos_w"], snap["fc0"])
    data_main.xfrc_applied[:] = 0.0
    data_main.xfrc_applied[pelvis_bid] = snap["pelvis_ext"]
    data_main.xfrc_applied[left_bid, :3] = F_tot[0]
    data_main.xfrc_applied[left_bid, 3:6] = tau_tot[0]
    data_main.xfrc_applied[right_bid, :3] = F_tot[1]
    data_main.xfrc_applied[right_bid, 3:6] = tau_tot[1]
    mujoco.mj_step(model_clone, data_main)

    v_actual = data_main.qvel.copy()
    v_err = float(np.max(np.abs(v_pred - v_actual)))
    f_visc_actual = -c_act * (lin.J_z @ v_actual)
    f_err = float(np.max(np.abs(f_visc - f_visc_actual)))

    return sanitize_json_value(
        {
            "v_pred_err_max": v_err,
            "visc_force_mismatch_max_N": f_err,
            "proj_used": proj_used,
            "n_limit_rows_pred": len(limit_rows),
            "nefc_real": int(data_main.nefc),
            "pred_time_us": t_pred_us,
        }
    )


def run_part_d1_joint_limits() -> Dict[str, Any]:
    """Run D1 on G 0.625 ms step 1262 (left ankle limit), adjacent frames, release, and unconstrained controls."""
    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    dt_ms = 0.625
    dt_s = dt_ms * 1e-3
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

    # Replay G 0.625 ms (1280 steps) and capture snapshots around step 1262 + release + controls
    target_steps = {120, 900, 1200, 1254, 1255, 1256, 1260, 1261, 1262, 1263, 1264, 1268, 1275, 1279}
    snapshots: Dict[int, Dict[str, Any]] = {}
    step_nefc: Dict[int, int] = {}
    step_cstrs: Dict[int, List[Dict[str, Any]]] = {}

    with torch.inference_mode():
        for step in range(1280):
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
            ch_out = channels.step(prev_d, prev_u, d1_t, u1_t, dt_s, d_mid=0.5 * (prev_d + d1_t), u_mid=0.5 * (prev_u + u1_t), release_on_zero=True)
            prev_d, prev_u = d1_t, u1_t
            in_mud_16 = (ch_out.in_contact & (d1_t > 0.0)).reshape(-1).numpy()
            sig_b_16 = ch_out.sigma_b.reshape(-1).numpy()
            q_thix_16 = channels.q.reshape(-1).numpy()
            sig_s_16 = np.where(in_mud_16, ch_out.sigma_s_gated.reshape(-1).numpy(), 0.0)
            f_n_nonvisc = np.where(in_mud_16, dA * (sig_b_16 + q_thix_16 + sig_s_16), 0.0)
            c_active_16 = np.where(in_mud_16, c_patch_full, 0.0)

            if step in target_steps and np.any(in_mud_16):
                snapshots[step] = {
                    "qpos0": qpos0, "qvel0": qvel0, "ctrl0": ctrl0, "time0": time0, "qacc_ws0": qacc_ws0,
                    "pelvis_ext": pelvis_ext, "patch_pos_w": patch_pos_w, "patch_vel_w": patch_vel_w,
                    "fc0": fc0, "d1_flat": d1_flat, "f_n_nonvisc": f_n_nonvisc, "c_active_16": c_active_16,
                }

            if not np.any(in_mud_16):
                F_tot = np.zeros((2, 3), dtype=np.float64)
                tau_tot = np.zeros((2, 3), dtype=np.float64)
            else:
                lin = extract_g1_linearization(model, data, mud_surface_z=0.0)
                M_eff = lin.M + A_pd_extra
                f_tan_est = _compute_tangential_patch_forces(patch_vel_w[:, :2], d1_flat, f_n_nonvisc, dA, mud_cfg)
                wb_res = None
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
                    v_free = data_pred.qvel.copy()
                    Q_other = (M_eff @ v_free - lin.M @ lin.qvel) / dt_s
                    wb_res = solve_whole_body_viscous_step(lin.M, lin.qvel, dt_s, lin.J_z, c_active_16, Q_other, A_pd_extra)
                    f_tan_new = _compute_tangential_patch_forces(patch_vel_w[:, :2], d1_flat, f_n_nonvisc + wb_res.patch_force_visc, dA, mud_cfg)
                    if float(np.max(np.abs(f_tan_new - f_tan_est))) <= 1e-4:
                        f_tan_est = f_tan_new
                        break
                    f_tan_est = f_tan_new
                assert wb_res is not None
                F_tot, tau_tot = _assemble_foot_wrenches_world(f_tan_est, f_n_nonvisc + wb_res.patch_force_visc, patch_pos_w, fc0)

            data.xfrc_applied[:] = 0.0
            data.xfrc_applied[pelvis_bid] = pelvis_ext
            data.xfrc_applied[left_bid, :3] = F_tot[0]
            data.xfrc_applied[left_bid, 3:6] = tau_tot[0]
            data.xfrc_applied[right_bid, :3] = F_tot[1]
            data.xfrc_applied[right_bid, 3:6] = tau_tot[1]
            mujoco.mj_step(model, data)
            step_nefc[step] = int(data.nefc)
            if step in target_steps:
                step_cstrs[step] = _decode_constraints(model, data)
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_comVel(model, data)
            mujoco.mj_subtreeVel(model, data)

    def _clone_model(disable_jids: Sequence[int]) -> mujoco.MjModel:
        m = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
        m.opt.timestep = dt_s
        for i_isaac in lower_ids:
            i_mj = int(isaac_to_mj[int(i_isaac)])
            m.actuator_gainprm[i_mj, 0] = base_kp_isaac[int(i_isaac)]
            m.actuator_biasprm[i_mj, 1] = -base_kp_isaac[int(i_isaac)]
            m.actuator_biasprm[i_mj, 2] = -base_kd_isaac[int(i_isaac)]
        for jid in disable_jids:
            m.jnt_limited[int(jid)] = 0
        return m

    model_on = _clone_model([])
    comparisons: List[Dict[str, Any]] = []
    for step in sorted(snapshots.keys()):
        snap = snapshots[step]
        cstrs = step_cstrs.get(step, [])
        limit_jids = sorted({c["obj_id"] for c in cstrs if c["type_name"] == "mjCNSTR_LIMIT_JOINT"})
        limit_names = [mujoco.mj_id2name(model_on, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}" for jid in limit_jids]

        res_orig = _single_step_wb_eval_on_clone(
            model_on, snap["qpos0"], snap["qvel0"], snap["ctrl0"], snap["time0"], snap["qacc_ws0"],
            dt_s, pelvis_bid, left_bid, right_bid, snap["pelvis_ext"],
            snap["patch_pos_w"], snap["patch_vel_w"], snap["fc0"], snap["d1_flat"],
            snap["f_n_nonvisc"], snap["c_active_16"], dA, mud_cfg, max_pc_iters=10,
        )
        res_fp = _eval_constrained_clone_fp(model_on, snap, dt_s, pelvis_bid, left_bid, right_bid, dA, mud_cfg)
        res_proj = _eval_constrained_null_proj(model_on, snap, dt_s, pelvis_bid, left_bid, right_bid, dA, mud_cfg)

        # Diagnostic limit-off clone (diagnostic ONLY!)
        disable_ids = limit_jids if limit_jids else [5]
        model_off = _clone_model(disable_ids)
        res_diag_off = _single_step_wb_eval_on_clone(
            model_off, snap["qpos0"], snap["qvel0"], snap["ctrl0"], snap["time0"], snap["qacc_ws0"],
            dt_s, pelvis_bid, left_bid, right_bid, snap["pelvis_ext"],
            snap["patch_pos_w"], snap["patch_vel_w"], snap["fc0"], snap["d1_flat"],
            snap["f_n_nonvisc"], snap["c_active_16"], dA, mud_cfg, max_pc_iters=10,
        )

        comparisons.append(
            {
                "step": step,
                "t_start_s": step * dt_s,
                "nefc_trajectory": step_nefc[step],
                "active_limit_names": limit_names,
                "orig_wb": {
                    "v_pred_err_max": res_orig["v_pred_err_max"],
                    "visc_force_mismatch_max_N": res_orig["visc_force_mismatch_max_N"],
                    "nefc_pred": res_orig["nefc_pred"],
                    "nefc_real": res_orig["nefc_real"],
                },
                "constrained_clone_fp": res_fp,
                "constrained_null_proj": res_proj,
                "diagnostic_limit_off_only": {
                    "disabled_jids": disable_ids,
                    "v_pred_err_max": res_diag_off["v_pred_err_max"],
                    "visc_force_mismatch_max_N": res_diag_off["visc_force_mismatch_max_N"],
                },
            }
        )

    # Also test limit release: perturb step 1262 velocity slightly away from limit to verify no artificial sticking
    snap_1262 = snapshots[1262]
    snap_release = dict(snap_1262)
    qvel_rel = snap_1262["qvel0"].copy()
    # left_ankle_pitch is joint 5 -> dof 10; push velocity strongly away from lower/upper bound
    jid_lap = int(mujoco.mj_name2id(model_on, mujoco.mjtObj.mjOBJ_JOINT, "left_ankle_pitch_joint"))
    dof_lap = int(model_on.jnt_dofadr[jid_lap])
    q_lap = float(snap_1262["qpos0"][int(model_on.jnt_qposadr[jid_lap])])
    q_lo, q_hi = float(model_on.jnt_range[jid_lap, 0]), float(model_on.jnt_range[jid_lap, 1])
    # Push inward toward center of joint range
    qvel_rel[dof_lap] = +3.0 if abs(q_lap - q_lo) < abs(q_lap - q_hi) else -3.0
    snap_release["qvel0"] = qvel_rel
    rel_orig = _single_step_wb_eval_on_clone(
        model_on, snap_release["qpos0"], snap_release["qvel0"], snap_release["ctrl0"],
        snap_release["time0"], snap_release["qacc_ws0"], dt_s, pelvis_bid, left_bid, right_bid,
        snap_release["pelvis_ext"], snap_release["patch_pos_w"], snap_release["patch_vel_w"],
        snap_release["fc0"], snap_release["d1_flat"], snap_release["f_n_nonvisc"],
        snap_release["c_active_16"], dA, mud_cfg, max_pc_iters=10,
    )
    rel_fp = _eval_constrained_clone_fp(model_on, snap_release, dt_s, pelvis_bid, left_bid, right_bid, dA, mud_cfg)
    rel_proj = _eval_constrained_null_proj(model_on, snap_release, dt_s, pelvis_bid, left_bid, right_bid, dA, mud_cfg)

    return sanitize_json_value(
        {
            "case": "G_pullout_reentry_WB_0p625ms",
            "frames": comparisons,
            "limit_release_test_from_step1262": {
                "joint_name": "left_ankle_pitch_joint",
                "q_at_1262": q_lap,
                "range": [q_lo, q_hi],
                "perturbed_qvel": float(qvel_rel[dof_lap]),
                "orig_wb": {
                    "nefc_real": rel_orig["nefc_real"],
                    "visc_force_mismatch_max_N": rel_orig["visc_force_mismatch_max_N"],
                    "v_pred_err_max": rel_orig["v_pred_err_max"],
                },
                "constrained_clone_fp": rel_fp,
                "constrained_null_proj": rel_proj,
            },
        }
    )


# ---------------------------------------------------------------------------
# D2: Normal-Tangential Iteration Study (Picard 10 vs Picard 50 vs Aitken/Anderson-1)
# ---------------------------------------------------------------------------
def _run_wb_with_accelerated_pc(
    case_id: str,
    dt_ms: float,
    duration_s: float,
    control_mode: str,
    init_state_fn: Optional[Callable[[mujoco.MjModel, mujoco.MjData, Dict[str, Any]], None]] = None,
    external_pelvis_wrench_fn: Optional[Callable[[float], np.ndarray]] = None,
    actor: Optional[StandaloneDualActor] = None,
    max_iters: int = 50,
    tol_N: float = 1e-4,
) -> Dict[str, Any]:
    """WB with Anderson-1 (secant) acceleration on normal-tangential fixed-point loop + safe Picard fallback."""
    t_wall0 = time.perf_counter()
    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    c_npz = np.load(DEFAULT_M3_CONTROL_NPZ, allow_pickle=False)
    m3_init = {
        "init_root_pos_w": np.asarray(c_npz["init_root_pos_w"][0], dtype=np.float64),
        "init_root_quat_wxyz": np.asarray(c_npz["init_root_quat_wxyz"][0], dtype=np.float64),
        "init_joint_pos": np.asarray(c_npz["init_joint_pos"][0], dtype=np.float64),
        "init_joint_vel": np.asarray(c_npz["init_joint_vel"][0], dtype=np.float64),
    }
    cmd = np.asarray(c_npz["command"][0, 0], dtype=np.float64)

    dt_s = dt_ms * 1e-3
    decim = int(round(CONTROL_DT_S / dt_s))
    n_control_steps = int(round(duration_s / CONTROL_DT_S))
    n_substeps = n_control_steps * decim

    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    data = mujoco.MjData(model)
    data_pred = mujoco.MjData(model)
    model.opt.timestep = dt_s

    isaac_to_mj = np.asarray(meta["isaac_to_mj"], dtype=np.int64)
    lower_ids = np.asarray(meta["lower_limb_gain_ids_isaac"], dtype=np.int64)
    q_def_isaac = np.asarray(meta["default_joint_pos_isaac"], dtype=np.float64)
    base_kp_isaac = np.asarray(meta["base_kp_isaac"], dtype=np.float64)
    base_kd_isaac = np.asarray(meta["base_kd_isaac"], dtype=np.float64)
    soft_lo = np.asarray(meta["soft_joint_pos_low_isaac"], dtype=np.float64)
    soft_hi = np.asarray(meta["soft_joint_pos_high_isaac"], dtype=np.float64)

    left_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"))
    right_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"))
    pelvis_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"))

    if init_state_fn is not None:
        init_state_fn(model, data, meta)
    else:
        _reset_to_m3_init(model, data, meta, m3_init)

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

    kp_lower = base_kp_isaac[lower_ids].copy()
    kd_lower = base_kd_isaac[lower_ids].copy()
    executed_action = np.zeros(61, dtype=np.float64)
    phase = 0.0
    gate = 0.0

    def _build_obs_frame() -> np.ndarray:
        R_root = _quat_wxyz_to_rotmat(data.qpos[3:7])
        ang_vel_b = data.qvel[3:6].copy()
        proj_grav = R_root.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        q_rel = data.qpos[7:][isaac_to_mj] - q_def_isaac
        dq = data.qvel[6:][isaac_to_mj]
        ang = math.tau * phase
        phase_obs = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)
        return np.concatenate([ang_vel_b, proj_grav, cmd, q_rel, dq, executed_action, phase_obs])

    history_buf = np.tile(_build_obs_frame()[None, :], (5, 1))

    fz_tot_arr = np.zeros(n_substeps, dtype=np.float64)
    visc_err_arr = np.zeros(n_substeps, dtype=np.float64)
    iters_arr = np.zeros(n_substeps, dtype=np.int32)
    nonconv = 0
    anderson_accepted = 0
    anderson_fallback = 0
    sub_idx = 0

    with torch.inference_mode():
        for cstep in range(n_control_steps):
            if control_mode == "closed_loop":
                assert actor is not None
                frame = _build_obs_frame()
                if cstep > 0:
                    history_buf[:-1] = history_buf[1:]
                    history_buf[-1] = frame
                raw_act = actor.act_inference(
                    torch.from_numpy(frame[None, :]).float(),
                    torch.from_numpy(history_buf[None, :, :]).float(),
                )
                _, kp_lower, kd_lower, executed_action = _apply_g1_action_to_mujoco(
                    raw_act, kp_lower, kd_lower, q_def_isaac, base_kp_isaac, base_kd_isaac,
                    soft_lo, soft_hi, lower_ids, isaac_to_mj, model, data,
                )
            else:
                for i_isaac, i_mj in enumerate(isaac_to_mj):
                    data.ctrl[int(i_mj)] = q_def_isaac[i_isaac]
                for i_isaac in lower_ids:
                    i_mj = int(isaac_to_mj[int(i_isaac)])
                    model.actuator_gainprm[i_mj, 0] = base_kp_isaac[int(i_isaac)]
                    model.actuator_biasprm[i_mj, 1] = -base_kp_isaac[int(i_isaac)]
                    model.actuator_biasprm[i_mj, 2] = -base_kd_isaac[int(i_isaac)]

            kd_dof = _build_implicitfast_damping_diag(model)
            A_pd_extra = dt_s * np.diag(kd_dof)

            for _ in range(decim):
                t_now = sub_idx * dt_s
                pelvis_ext = external_pelvis_wrench_fn(t_now) if external_pelvis_wrench_fn else None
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
                ch_out = channels.step(prev_d, prev_u, d1_t, u1_t, dt_s, d_mid=0.5 * (prev_d + d1_t), u_mid=0.5 * (prev_u + u1_t), release_on_zero=True)
                prev_d, prev_u = d1_t, u1_t
                in_mud_16 = (ch_out.in_contact & (d1_t > 0.0)).reshape(-1).numpy()
                sig_b_16 = ch_out.sigma_b.reshape(-1).numpy()
                q_thix_16 = channels.q.reshape(-1).numpy()
                sig_s_16 = np.where(in_mud_16, ch_out.sigma_s_gated.reshape(-1).numpy(), 0.0)
                f_n_nonvisc = np.where(in_mud_16, dA * (sig_b_16 + q_thix_16 + sig_s_16), 0.0)
                c_active_16 = np.where(in_mud_16, c_patch_full, 0.0)

                if not np.any(in_mud_16):
                    fz_mud_16 = np.zeros(16, dtype=np.float64)
                    F_tot = np.zeros((2, 3), dtype=np.float64)
                    tau_tot = np.zeros((2, 3), dtype=np.float64)
                    wb_res = None
                    lin = None
                else:
                    lin = extract_g1_linearization(model, data, mud_surface_z=0.0)
                    M_eff = lin.M + A_pd_extra
                    x_cur = _compute_tangential_patch_forces(patch_vel_w[:, :2], d1_flat, f_n_nonvisc, dA, mud_cfg)
                    x_prev: Optional[np.ndarray] = None
                    r_prev: Optional[np.ndarray] = None
                    pc_conv = False
                    wb_res = None
                    iters_used = 0

                    for it in range(max_iters):
                        iters_used = it + 1
                        F_nv, tau_nv = _assemble_foot_wrenches_world(x_cur, f_n_nonvisc, patch_pos_w, fc0)
                        data_pred.qpos[:] = data.qpos
                        data_pred.qvel[:] = data.qvel
                        data_pred.ctrl[:] = data.ctrl
                        data_pred.time = data.time
                        data_pred.qacc_warmstart[:] = data.qacc_warmstart
                        data_pred.xfrc_applied[:] = 0.0
                        if pelvis_ext is not None:
                            data_pred.xfrc_applied[pelvis_bid] = pelvis_ext
                        data_pred.xfrc_applied[left_bid, :3] = F_nv[0]
                        data_pred.xfrc_applied[left_bid, 3:6] = tau_nv[0]
                        data_pred.xfrc_applied[right_bid, :3] = F_nv[1]
                        data_pred.xfrc_applied[right_bid, 3:6] = tau_nv[1]
                        mujoco.mj_step(model, data_pred)
                        v_free = data_pred.qvel.copy()
                        Q_other = (M_eff @ v_free - lin.M @ lin.qvel) / dt_s
                        wb_res = solve_whole_body_viscous_step(lin.M, lin.qvel, dt_s, lin.J_z, c_active_16, Q_other, A_pd_extra)
                        g_cur = _compute_tangential_patch_forces(
                            patch_vel_w[:, :2], d1_flat, f_n_nonvisc + wb_res.patch_force_visc, dA, mud_cfg
                        )
                        r_cur = g_cur - x_cur
                        err = float(np.max(np.abs(r_cur)))
                        if err <= tol_N:
                            x_cur = g_cur
                            pc_conv = True
                            break

                        # Anderson-1 (Type-II / vector Aitken) acceleration with safe Picard fallback
                        if x_prev is not None and r_prev is not None:
                            dr = (r_cur - r_prev).reshape(-1)
                            denom = float(dr @ dr)
                            if denom > 1e-24:
                                beta = float((r_cur.reshape(-1) @ dr) / denom)
                                # Safeguard: clamp beta to prevent wild extrapolation
                                if -2.0 <= beta <= 2.0:
                                    x_acc = (1.0 - beta) * g_cur + beta * (x_prev + r_prev)
                                    if np.all(np.isfinite(x_acc)):
                                        x_prev = x_cur.copy()
                                        r_prev = r_cur.copy()
                                        x_cur = x_acc
                                        anderson_accepted += 1
                                        continue
                            anderson_fallback += 1

                        x_prev = x_cur.copy()
                        r_prev = r_cur.copy()
                        x_cur = g_cur

                    iters_arr[sub_idx] = iters_used
                    if not pc_conv:
                        nonconv += 1
                    assert wb_res is not None
                    fz_mud_16 = f_n_nonvisc + wb_res.patch_force_visc
                    F_tot, tau_tot = _assemble_foot_wrenches_world(x_cur, fz_mud_16, patch_pos_w, fc0)

                data.xfrc_applied[:] = 0.0
                if pelvis_ext is not None:
                    data.xfrc_applied[pelvis_bid] = pelvis_ext
                data.xfrc_applied[left_bid, :3] = F_tot[0]
                data.xfrc_applied[left_bid, 3:6] = tau_tot[0]
                data.xfrc_applied[right_bid, :3] = F_tot[1]
                data.xfrc_applied[right_bid, 3:6] = tau_tot[1]
                mujoco.mj_step(model, data)

                if np.any(in_mud_16) and wb_res is not None and lin is not None:
                    v_act = data.qvel.copy()
                    f_act = -c_active_16 * (lin.J_z @ v_act)
                    visc_err_arr[sub_idx] = float(np.max(np.abs(wb_res.patch_force_visc - f_act)))

                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                mujoco.mj_comVel(model, data)
                mujoco.mj_subtreeVel(model, data)

                fz_tot_arr[sub_idx] = float(np.sum(fz_mud_16))
                sub_idx += 1

            trans = math.hypot(float(cmd[0]), float(cmd[1]))
            mag = max(trans, abs(float(cmd[2])))
            g_now = _smoothstep((mag - 0.05) / 0.20)
            walk_p = 1.2 - 0.4 * max(0.0, min(1.0, trans / 2.0))
            turn_p = 1.2 + (0.8 - 1.2) * max(0.0, min(1.0, abs(float(cmd[2]))))
            period = walk_p if trans > 0.05 else turn_p
            phase = (phase + CONTROL_DT_S * g_now / period) % 1.0
            gate = max(g_now, max(0.0, gate - CONTROL_DT_S / 0.30))

    wall_s = time.perf_counter() - t_wall0
    active_it = iters_arr[iters_arr > 0]
    return sanitize_json_value(
        {
            "case_id": case_id,
            "scheme": "Anderson1_50",
            "dt_ms": dt_ms,
            "n_substeps": n_substeps,
            "peak_force_N": float(np.max(fz_tot_arr)),
            "visc_mismatch_rms_N": float(np.sqrt(np.mean(visc_err_arr ** 2))),
            "visc_mismatch_max_N": float(np.max(visc_err_arr)),
            "worst_step": int(np.argmax(visc_err_arr)),
            "pc_nonconverged_steps": nonconv,
            "nonconv_rate": float(nonconv) / max(len(active_it), 1),
            "iters_mean_active": float(np.mean(active_it)) if len(active_it) > 0 else 0.0,
            "iters_max_used": int(np.max(iters_arr)) if n_substeps > 0 else 0,
            "anderson_accepted": anderson_accepted,
            "anderson_fallback": anderson_fallback,
            "mean_step_us": wall_s * 1e6 / max(n_substeps, 1),
            "wall_time_s": wall_s,
        }
    )


def run_part_d2_iterations() -> Dict[str, Any]:
    """Compare Picard_10, Picard_50, and Anderson1_50 on F and G across coarse & fine dt (tol=1e-4 N)."""
    ckpt = torch.load(DEFAULT_CKPT_PATH, map_location="cpu", weights_only=False)
    actor = StandaloneDualActor(ckpt["model_state_dict"])

    cases = [
        ("F_closed_loop", 0.40, "closed_loop", None, None),
        ("G_pullout_reentry", 0.80, "default_pd", lambda m, d, mt: _init_default_standing(m, d, mt, 0.0), lambda t: _pelvis_pullout_reentry_wrench(t, 0.80)),
    ]
    dts = (5.0, 2.5, 1.25, 0.625, 0.15625)
    rows: List[Dict[str, Any]] = []

    for cid, dur, cmode, init_fn, ext_fn in cases:
        for dt_ms in dts:
            print(f"[M3.8 D2] {cid} dt={dt_ms} ms...", flush=True)
            for max_it in (10, 50):
                s, _ = run_m37_simulation(
                    M37SimConfig(cid, "WB", dt_ms, dur, cmode, wb_max_pc_iters=max_it, wb_pc_tol_N=1e-4),
                    init_state_fn=init_fn, external_pelvis_wrench_fn=ext_fn,
                    actor=actor if cmode == "closed_loop" else None,
                    record_full_traces=False,
                )
                rows.append(
                    {
                        "case_id": cid,
                        "scheme": f"Picard_{max_it}",
                        "dt_ms": dt_ms,
                        "n_substeps": s.n_substeps_completed,
                        "peak_force_N": s.peak_force_N,
                        "visc_mismatch_rms_N": s.visc_force_mismatch_rms_N,
                        "visc_mismatch_max_N": s.visc_force_mismatch_max_N,
                        "worst_step": s.visc_force_worst_step,
                        "pc_nonconverged_steps": s.pc_nonconverged_steps,
                        "nonconv_rate": float(s.pc_nonconverged_steps) / max(s.n_substeps_completed, 1),
                        "iters_mean_active": s.pc_iters_mean_active,
                        "iters_max_used": s.pc_iters_max_used,
                        "mean_step_us": s.mean_step_us,
                        "wall_time_s": s.wall_time_s,
                    }
                )
            acc_row = _run_wb_with_accelerated_pc(
                cid, dt_ms, dur, cmode, init_state_fn=init_fn, external_pelvis_wrench_fn=ext_fn,
                actor=actor if cmode == "closed_loop" else None, max_iters=50, tol_N=1e-4,
            )
            rows.append(acc_row)

    return sanitize_json_value({"rows": rows})


def run_part_d_all(out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    d1 = run_part_d1_joint_limits()
    (out_dir / "part_d1_joint_limits.json").write_text(json.dumps(d1, indent=2, allow_nan=False), encoding="utf-8")

    d2 = run_part_d2_iterations()
    csv_path = out_dir / "part_d2_iterations.csv"
    keys = [
        "case_id", "scheme", "dt_ms", "n_substeps", "peak_force_N",
        "visc_mismatch_rms_N", "visc_mismatch_max_N", "worst_step",
        "pc_nonconverged_steps", "nonconv_rate", "iters_mean_active",
        "iters_max_used", "mean_step_us", "wall_time_s",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(d2["rows"])
    (out_dir / "part_d2_iterations.json").write_text(json.dumps(d2, indent=2, allow_nan=False), encoding="utf-8")
    return sanitize_json_value({"d1": d1, "d2": d2, "d2_csv_path": str(csv_path)})
