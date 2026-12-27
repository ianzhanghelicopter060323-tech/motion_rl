"""M3.7-R R4: Same-state joint-limit controlled comparison on Experiment G (WB 0.625 ms).

At selected substeps (worst error frame ~0.78875 s, top-5 error frames, pre/post limit frames,
and unconstrained control frames), clones the EXACT step-start state, control, mud forces,
and warmstart into two isolated MuJoCo models:
  - Clone A (Original): all joint limits intact.
  - Clone B (Diagnostic Only): target active joint limit(s) disabled (`model.jnt_limited[jid] = 0`).

Executes the exact same 1-step WB linear prediction + 1-step mj_step on both clones from the
identical step-start state, cleanly isolating joint-limit constraint error from tangential
switching, contact collision, and actuator saturation.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch

from mud_GPU_env.batched_d4a import BatchedScalarMudChannel
from mud_GPU_env.batched_foot import quat_wxyz_to_rotmat
from mud_GPU_env.params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL, UnresolvedAssumptions
from mud_CPU_env.exp_d_mujoco import CONTROL_DT_S, DEFAULT_META_PATH, DEFAULT_XML_PATH, _read_foot_state_world
from mud_CPU_env.m36_mujoco_extract import build_sole_local_points, extract_g1_linearization
from mud_CPU_env.m36_solver import solve_whole_body_viscous_step
from mud_CPU_env.m37_coupling import (
    _assemble_foot_wrenches_world,
    _build_implicitfast_damping_diag,
    _compute_tangential_patch_forces,
)
from mud_CPU_env.m37_experiments import _init_default_standing, _pelvis_pullout_reentry_wrench
from mud_CPU_env.metrics import sanitize_json_value


def _decode_constraints(model: mujoco.MjModel, data: mujoco.MjData) -> List[Dict[str, Any]]:
    nefc = int(data.nefc)
    out: List[Dict[str, Any]] = []
    for k in range(nefc):
        ctype = int(data.efc_type[k])
        cid = int(data.efc_id[k])
        cforce = float(data.efc_force[k])
        cname = "UNKNOWN"
        obj_name = ""
        if ctype == int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT):
            cname = "mjCNSTR_LIMIT_JOINT"
            obj_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, cid) or f"joint_{cid}"
        elif ctype == int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS):
            cname = "mjCNSTR_CONTACT_FRICTIONLESS"
        elif ctype == int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL):
            cname = "mjCNSTR_CONTACT_PYRAMIDAL"
        elif ctype == int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC):
            cname = "mjCNSTR_CONTACT_ELLIPTIC"
        elif ctype == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY):
            cname = "mjCNSTR_EQUALITY"
        elif ctype == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF):
            cname = "mjCNSTR_FRICTION_DOF"
        elif ctype == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON):
            cname = "mjCNSTR_FRICTION_TENDON"
        out.append({"type_id": ctype, "type_name": cname, "obj_id": cid, "obj_name": obj_name, "efc_force": cforce})
    return out


def _single_step_wb_eval_on_clone(
    model_clone: mujoco.MjModel,
    qpos0: np.ndarray,
    qvel0: np.ndarray,
    ctrl0: np.ndarray,
    time0: float,
    qacc_ws0: np.ndarray,
    dt_s: float,
    pelvis_bid: int,
    left_bid: int,
    right_bid: int,
    pelvis_ext: np.ndarray,
    patch_pos_w: np.ndarray,
    patch_vel_w: np.ndarray,
    fc0: np.ndarray,
    d1_flat: np.ndarray,
    f_n_nonvisc: np.ndarray,
    c_active_16: np.ndarray,
    dA: float,
    mud_cfg: BatchedMudFootConfig,
    max_pc_iters: int = 10,
    pc_tol_N: float = 1e-4,
) -> Dict[str, Any]:
    """Run exact 1-step WB predictor + 1-step real mj_step on an isolated model clone from identical step-start state."""
    data_main = mujoco.MjData(model_clone)
    data_pred = mujoco.MjData(model_clone)
    data_main.qpos[:] = qpos0
    data_main.qvel[:] = qvel0
    data_main.ctrl[:] = ctrl0
    data_main.time = time0
    data_main.qacc_warmstart[:] = qacc_ws0
    mujoco.mj_forward(model_clone, data_main)
    mujoco.mj_subtreeVel(model_clone, data_main)

    kd_dof = _build_implicitfast_damping_diag(model_clone)
    A_pd_extra = dt_s * np.diag(kd_dof)
    lin = extract_g1_linearization(model_clone, data_main, mud_surface_z=mud_cfg.mud_surface_z)
    M_eff = lin.M + A_pd_extra

    f_tan_est = _compute_tangential_patch_forces(patch_vel_w[:, :2], d1_flat, f_n_nonvisc, dA, mud_cfg)
    wb_res = None
    tan_diff = 0.0
    iters_used = 0
    for it in range(max_pc_iters):
        iters_used = it + 1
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
        mujoco.mj_step(model_clone, data_pred)
        v_free = data_pred.qvel.copy()

        Q_other = (M_eff @ v_free - lin.M @ lin.qvel) / dt_s
        wb_res = solve_whole_body_viscous_step(
            M=lin.M,
            v=lin.qvel,
            h=dt_s,
            J=lin.J_z,
            c=c_active_16,
            Q_other=Q_other,
            A_pd_extra=A_pd_extra,
        )
        fz_wb = f_n_nonvisc + wb_res.patch_force_visc
        f_tan_new = _compute_tangential_patch_forces(patch_vel_w[:, :2], d1_flat, fz_wb, dA, mud_cfg)
        tan_diff = float(np.max(np.abs(f_tan_new - f_tan_est)))
        f_tan_est = f_tan_new
        if tan_diff <= pc_tol_N:
            break

    assert wb_res is not None
    fz_mud = f_n_nonvisc + wb_res.patch_force_visc
    F_tot, tau_tot = _assemble_foot_wrenches_world(f_tan_est, fz_mud, patch_pos_w, fc0)
    data_main.xfrc_applied[:] = 0.0
    data_main.xfrc_applied[pelvis_bid] = pelvis_ext
    data_main.xfrc_applied[left_bid, :3] = F_tot[0]
    data_main.xfrc_applied[left_bid, 3:6] = tau_tot[0]
    data_main.xfrc_applied[right_bid, :3] = F_tot[1]
    data_main.xfrc_applied[right_bid, 3:6] = tau_tot[1]
    mujoco.mj_step(model_clone, data_main)

    v_actual = data_main.qvel.copy()
    v_pred = wb_res.v1
    v_err = float(np.max(np.abs(v_pred - v_actual)))
    f_visc_actual = -c_active_16 * (lin.J_z @ v_actual)
    f_err = float(np.max(np.abs(wb_res.patch_force_visc - f_visc_actual)))
    cstrs = _decode_constraints(model_clone, data_main)

    # Check actuator saturation
    sat_count = 0
    for a_i in range(model_clone.nu):
        if model_clone.actuator_forcelimited[a_i]:
            lo, hi = float(model_clone.actuator_forcerange[a_i, 0]), float(model_clone.actuator_forcerange[a_i, 1])
            af = float(data_main.actuator_force[a_i])
            if af <= lo + 1e-6 or af >= hi - 1e-6:
                sat_count += 1

    return sanitize_json_value(
        {
            "v_pred_err_max": v_err,
            "visc_force_mismatch_max_N": f_err,
            "pc_iters_used": iters_used,
            "pc_tan_residual_N": tan_diff,
            "nefc_real": int(data_main.nefc),
            "nefc_pred": int(data_pred.nefc),
            "ncon_real": int(data_main.ncon),
            "actuator_saturated_count": sat_count,
            "constraints_real": cstrs,
            "constraints_pred": _decode_constraints(model_clone, data_pred),
        }
    )


def run_r4_joint_limit_controlled_study(
    dt_ms: float = 0.625,
    duration_s: float = 0.80,
    max_pc_iters: int = 10,
) -> Dict[str, Any]:
    """Replay G (WB 0.625 ms), profile all 1280 steps, and perform same-state joint-limit ON vs OFF comparison."""
    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    dt_s = dt_ms * 1e-3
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
        params=params,
        assumptions=assumptions,
        use_viscous_implicit_06kg=False,
        tangential_control_enabled=True,
        suction_enabled=True,
        hard_bottom_z_m=None,
        mud_surface_z=0.0,
    )
    channels = BatchedScalarMudChannel(
        batch_shape=(1, 2, 8),
        params=params,
        assumptions=assumptions,
        sigma_Y_mode="table",
        device="cpu",
        dtype=torch.float64,
    )
    channels.reset()
    prev_d = torch.zeros((1, 2, 8), dtype=torch.float64)
    prev_u = torch.zeros((1, 2, 8), dtype=torch.float64)
    c_patch_full = float(dA * params.eta_inf / assumptions.Lc)

    n_steps = int(round(duration_s / dt_s))
    per_step_records: List[Dict[str, Any]] = []
    snapshots: Dict[int, Dict[str, Any]] = {}

    with torch.inference_mode():
        for step in range(n_steps):
            t_now = step * dt_s
            pelvis_ext = _pelvis_pullout_reentry_wrench(t_now, 0.80)

            qpos0 = data.qpos.copy()
            qvel0 = data.qvel.copy()
            ctrl0 = data.ctrl.copy()
            time0 = float(data.time)
            qacc_ws0 = data.qacc_warmstart.copy()

            fp0, fq0, fc0, flv0, fav0 = _read_foot_state_world(model, data, left_bid, right_bid)
            R0 = quat_wxyz_to_rotmat(torch.from_numpy(fq0)).numpy()
            patch_pos_w = np.zeros((16, 3), dtype=np.float64)
            patch_vel_w = np.zeros((16, 3), dtype=np.float64)
            for fi in range(2):
                sl = slice(fi * 8, (fi + 1) * 8)
                r_w = fp0[fi][None, :] + (pts_local @ R0[fi].T)
                arm = r_w - fc0[fi][None, :]
                v_w = flv0[fi][None, :] + np.cross(fav0[fi][None, :], arm)
                patch_pos_w[sl] = r_w
                patch_vel_w[sl] = v_w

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
            sig_b_16 = ch_out.sigma_b.reshape(-1).numpy()
            q_thix_16 = channels.q.reshape(-1).numpy()
            sig_s_16 = np.where(in_mud_16, ch_out.sigma_s_gated.reshape(-1).numpy(), 0.0)
            f_n_nonvisc = np.where(in_mud_16, dA * (sig_b_16 + q_thix_16 + sig_s_16), 0.0)
            c_active_16 = np.where(in_mud_16, c_patch_full, 0.0)

            f_err = 0.0
            v_err = 0.0
            if not np.any(in_mud_16):
                F_tot = np.zeros((2, 3), dtype=np.float64)
                tau_tot = np.zeros((2, 3), dtype=np.float64)
            else:
                lin = extract_g1_linearization(model, data, mud_surface_z=0.0)
                M_eff = lin.M + A_pd_extra
                f_tan_est = _compute_tangential_patch_forces(patch_vel_w[:, :2], d1_flat, f_n_nonvisc, dA, mud_cfg)
                wb_res = None
                for _it in range(max_pc_iters):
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
                    wb_res = solve_whole_body_viscous_step(
                        M=lin.M, v=lin.qvel, h=dt_s, J=lin.J_z, c=c_active_16, Q_other=Q_other, A_pd_extra=A_pd_extra
                    )
                    fz_wb = f_n_nonvisc + wb_res.patch_force_visc
                    f_tan_new = _compute_tangential_patch_forces(patch_vel_w[:, :2], d1_flat, fz_wb, dA, mud_cfg)
                    tan_diff = float(np.max(np.abs(f_tan_new - f_tan_est)))
                    f_tan_est = f_tan_new
                    if tan_diff <= 1e-4:
                        break
                assert wb_res is not None
                fz_mud = f_n_nonvisc + wb_res.patch_force_visc
                F_tot, tau_tot = _assemble_foot_wrenches_world(f_tan_est, fz_mud, patch_pos_w, fc0)

            data.xfrc_applied[:] = 0.0
            data.xfrc_applied[pelvis_bid] = pelvis_ext
            data.xfrc_applied[left_bid, :3] = F_tot[0]
            data.xfrc_applied[left_bid, 3:6] = tau_tot[0]
            data.xfrc_applied[right_bid, :3] = F_tot[1]
            data.xfrc_applied[right_bid, 3:6] = tau_tot[1]
            mujoco.mj_step(model, data)

            nefc = int(data.nefc)
            cstrs = _decode_constraints(model, data) if nefc > 0 else []
            if np.any(in_mud_16):
                v_actual = data.qvel.copy()
                v_err = float(np.max(np.abs(wb_res.v1 - v_actual)))
                f_visc_actual = -c_active_16 * (lin.J_z @ v_actual)
                f_err = float(np.max(np.abs(wb_res.patch_force_visc - f_visc_actual)))

            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_comVel(model, data)
            mujoco.mj_subtreeVel(model, data)

            rec = {
                "step": step,
                "t_start_s": t_now,
                "in_mud": bool(np.any(in_mud_16)),
                "nefc": nefc,
                "ncon": int(data.ncon),
                "v_pred_err_max": v_err,
                "visc_force_mismatch_max_N": f_err,
                "constraints": cstrs,
            }
            per_step_records.append(rec)

            # Save snapshot for constrained steps, high-error steps, or boundary/unconstrained controls
            if np.any(in_mud_16) and (nefc > 0 or f_err > 1e-3 or step in (120, 200, 900, 1200, 1255, 1256, 1261, 1262, 1263)):
                snapshots[step] = {
                    "qpos0": qpos0,
                    "qvel0": qvel0,
                    "ctrl0": ctrl0,
                    "time0": time0,
                    "qacc_ws0": qacc_ws0,
                    "pelvis_ext": pelvis_ext,
                    "patch_pos_w": patch_pos_w,
                    "patch_vel_w": patch_vel_w,
                    "fc0": fc0,
                    "d1_flat": d1_flat,
                    "f_n_nonvisc": f_n_nonvisc,
                    "c_active_16": c_active_16,
                }

    # Global error distribution: constrained vs unconstrained
    cstr_errs = [r["visc_force_mismatch_max_N"] for r in per_step_records if r["nefc"] > 0]
    uncstr_errs = [r["visc_force_mismatch_max_N"] for r in per_step_records if r["nefc"] == 0]
    gt_0p01 = [r for r in per_step_records if r["visc_force_mismatch_max_N"] > 0.01]
    gt_0p01_with_cstr = [r for r in gt_0p01 if r["nefc"] > 0]

    # Select frames for same-state ON vs OFF comparison:
    #   - Worst 3 frames by visc_force_mismatch_max_N
    #   - Frame right before worst limit activates (first constrained frame near worst - 1)
    #   - Unconstrained in-mud control frames
    ranked = sorted([r for r in per_step_records if r["step"] in snapshots], key=lambda x: x["visc_force_mismatch_max_N"], reverse=True)
    worst_step = ranked[0]["step"]
    selected_steps: List[Tuple[str, int]] = []
    for idx_r, rr in enumerate(ranked[:3]):
        selected_steps.append((f"top_{idx_r+1}_error", rr["step"]))
    # Add pre-limit frame right before worst_step's constrained run
    pre_step = worst_step
    while pre_step > 0 and per_step_records[pre_step]["nefc"] > 0:
        pre_step -= 1
    if pre_step in snapshots and pre_step not in [s for _, s in selected_steps]:
        selected_steps.append(("pre_limit_boundary", pre_step))
    # Add unconstrained controls
    for ctrl_s in (120, 900, 1200):
        if ctrl_s in snapshots and per_step_records[ctrl_s]["nefc"] == 0 and ctrl_s not in [s for _, s in selected_steps]:
            selected_steps.append((f"unconstrained_ctrl_{ctrl_s}", ctrl_s))

    # Build isolated diagnostic clone models (Original vs Target Limit Disabled)
    def _make_model_clone(disable_jnt_ids: Sequence[int]) -> mujoco.MjModel:
        m = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
        m.opt.timestep = dt_s
        for i_isaac in lower_ids:
            i_mj = int(isaac_to_mj[int(i_isaac)])
            m.actuator_gainprm[i_mj, 0] = base_kp_isaac[int(i_isaac)]
            m.actuator_biasprm[i_mj, 1] = -base_kp_isaac[int(i_isaac)]
            m.actuator_biasprm[i_mj, 2] = -base_kd_isaac[int(i_isaac)]
        for jid in disable_jnt_ids:
            m.jnt_limited[int(jid)] = 0
        return m

    model_orig = _make_model_clone([])
    controlled_comparisons: List[Dict[str, Any]] = []

    for label, step in selected_steps:
        snap = snapshots[step]
        rec = per_step_records[step]
        limit_jids = sorted({c["obj_id"] for c in rec["constraints"] if c["type_name"] == "mjCNSTR_LIMIT_JOINT"})
        limit_names = [mujoco.mj_id2name(model_orig, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}" for jid in limit_jids]

        res_on = _single_step_wb_eval_on_clone(
            model_orig,
            snap["qpos0"], snap["qvel0"], snap["ctrl0"], snap["time0"], snap["qacc_ws0"],
            dt_s, pelvis_bid, left_bid, right_bid, snap["pelvis_ext"],
            snap["patch_pos_w"], snap["patch_vel_w"], snap["fc0"], snap["d1_flat"],
            snap["f_n_nonvisc"], snap["c_active_16"], dA, mud_cfg, max_pc_iters=max_pc_iters,
        )

        # If joint limits were active at this step, disable ONLY those active joint limits in Clone B
        # Otherwise (unconstrained frame), disable left_ankle_pitch (joint 5) as negative control
        disable_ids = limit_jids if limit_jids else [5]
        model_off = _make_model_clone(disable_ids)
        res_off = _single_step_wb_eval_on_clone(
            model_off,
            snap["qpos0"], snap["qvel0"], snap["ctrl0"], snap["time0"], snap["qacc_ws0"],
            dt_s, pelvis_bid, left_bid, right_bid, snap["pelvis_ext"],
            snap["patch_pos_w"], snap["patch_vel_w"], snap["fc0"], snap["d1_flat"],
            snap["f_n_nonvisc"], snap["c_active_16"], dA, mud_cfg, max_pc_iters=max_pc_iters,
        )

        controlled_comparisons.append(
            {
                "label": label,
                "step": step,
                "t_start_s": rec["t_start_s"],
                "active_limit_joint_ids": limit_jids,
                "active_limit_joint_names": limit_names,
                "disabled_in_clone_b_ids": disable_ids,
                "clone_a_limits_on": res_on,
                "clone_b_limits_off": res_off,
                "visc_err_drop_ratio": (
                    (res_on["visc_force_mismatch_max_N"] / max(res_off["visc_force_mismatch_max_N"], 1e-15))
                    if res_on["visc_force_mismatch_max_N"] > 0
                    else 1.0
                ),
            }
        )

    return sanitize_json_value(
        {
            "case_id": "R4_G_WB_0p625ms_joint_limit_study",
            "dt_ms": dt_ms,
            "duration_s": duration_s,
            "n_steps": n_steps,
            "n_constrained_steps": len(cstr_errs),
            "n_unconstrained_steps": len(uncstr_errs),
            "n_steps_visc_err_gt_0p01N": len(gt_0p01),
            "n_steps_visc_err_gt_0p01N_with_cstr": len(gt_0p01_with_cstr),
            "constrained_visc_err_max_N": float(max(cstr_errs)) if cstr_errs else 0.0,
            "constrained_visc_err_p95_N": float(np.percentile(cstr_errs, 95)) if cstr_errs else 0.0,
            "unconstrained_visc_err_max_N": float(max(uncstr_errs)) if uncstr_errs else 0.0,
            "unconstrained_visc_err_p95_N": float(np.percentile(uncstr_errs, 95)) if uncstr_errs else 0.0,
            "controlled_comparisons": controlled_comparisons,
        }
    )
