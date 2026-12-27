"""M3.9 Part 2A: Real Isaac Lab Single-Env Synchronous External Wrench & Dynamics Audit on G1.

Verifies on the REAL Unitree G1 Articulation in groundless Isaac Lab (num_envs=1, seed=42):
  1. Zero-force vs known non-zero force control on identical reset state.
  2. Coordinate frame consistency (`is_global=False` via `world_wrench_to_body_frame` vs `is_global=True`
     if supported) on a tilted/rotated foot link.
  3. COM torque / eccentric lever arm response (`tau_w = (r_apply - r_com) x F_w`).
  4. Timing, once-per-substep application, and clean zeroing on the immediately following substep
     (no lag, no double-count, no lingering ghost force).
  5. Isaac actual PhysX dynamics audit:
     - `get_generalized_mass_matrices()` shape, symmetry, SPD, condition number
     - `get_jacobians()` shape & index convention (floating-base + joints, link vs COM)
     - Floating-base velocity order (world linear vel + world vs body angular vel)
     - Gravity / Coriolis bias availability (`get_gravity_compensation_forces`, `get_coriolis_and_centrifugal_compensation_forces`)
     - Actuator PD stiffness/damping, armature, joint limits
     - Quantitative 1-step linear response match: actual `(v_force - v_zero)` vs `h * M^{-1} J^T w`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .isaac_adapter import FOOT_BODY_NAMES
from .probe_rigid import safe_close_sim_and_app, validate_dt
from .wrench_utils import compute_eccentric_torque_w, world_wrench_to_body_frame

REPO_ROOT = Path(__file__).resolve().parents[2]


def _disable_ground_plane_colliders(ground_root_prefix: str = "/World/ground") -> int:
    import omni.usd
    from pxr import UsdPhysics

    stage = omni.usd.get_context().get_stage()
    disabled = 0
    for prim in stage.Traverse():
        path_str = prim.GetPath().pathString
        if path_str == ground_root_prefix or path_str.startswith(ground_root_prefix + "/"):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                api = UsdPhysics.CollisionAPI(prim)
                api.GetCollisionEnabledAttr().Set(False)
                disabled += 1
    return disabled


def compute_linear_response_prediction(
    M: torch.Tensor,         # (nv, nv)
    J_body: torch.Tensor,    # (6, nv)
    wrench_w: torch.Tensor,  # (6,) [F_w(3), tau_w(3)]
    dt: float,
    kd_diag: Optional[torch.Tensor] = None,
    kp_diag: Optional[torch.Tensor] = None,
    armature_diag: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Pure-PyTorch helper: predict 1-step generalized velocity delta dv = h * M_eff^{-1} J^T w."""
    M64 = 0.5 * (M.to(torch.float64) + M.to(torch.float64).T)
    J64 = J_body.to(torch.float64)
    w64 = wrench_w.to(torch.float64)
    rhs = float(dt) * (J64.T @ w64)

    dv_bare = torch.linalg.solve(M64, rhs)
    out: Dict[str, Any] = {
        "dv_bare": dv_bare,
        "dfoot_bare": J64 @ dv_bare,
    }
    if kd_diag is not None:
        M_kd = M64 + float(dt) * torch.diag(kd_diag.to(torch.float64))
        dv_kd = torch.linalg.solve(M_kd, rhs)
        out["dv_with_kd"] = dv_kd
        out["dfoot_with_kd"] = J64 @ dv_kd
    if armature_diag is not None and kd_diag is not None:
        M_arm_kd = M64 + torch.diag(armature_diag.to(torch.float64)) + float(dt) * torch.diag(kd_diag.to(torch.float64))
        if kp_diag is not None:
            M_arm_kd = M_arm_kd + (float(dt) ** 2) * torch.diag(kp_diag.to(torch.float64))
        dv_full = torch.linalg.solve(M_arm_kd, rhs)
        out["dv_with_arm_kd_kp"] = dv_full
        out["dfoot_with_arm_kd_kp"] = J64 @ dv_full
    return out


def _snapshot_g1_state(robot: Any) -> Dict[str, torch.Tensor]:
    snap = {
        "root_pose": robot.data.root_pose_w.clone(),
        "root_vel": robot.data.root_vel_w.clone(),
        "joint_pos": robot.data.joint_pos.clone(),
        "joint_vel": robot.data.joint_vel.clone(),
        "joint_pos_target": robot.data.joint_pos_target.clone(),
    }
    if hasattr(robot.data, "joint_vel_target"):
        snap["joint_vel_target"] = robot.data.joint_vel_target.clone()
    if hasattr(robot.data, "joint_effort_target"):
        snap["joint_effort_target"] = robot.data.joint_effort_target.clone()
    return snap


def _restore_g1_state(robot: Any, snap: Dict[str, torch.Tensor], sim_dt: float, use_pos_as_target: bool = False) -> None:
    robot.reset()
    zeros = torch.zeros_like(robot._external_force_b)
    robot.set_external_force_and_torque(zeros, zeros, is_global=False)
    robot.write_root_pose_to_sim(snap["root_pose"].clone())
    robot.write_root_velocity_to_sim(snap["root_vel"].clone())
    robot.write_joint_state_to_sim(snap["joint_pos"].clone(), snap["joint_vel"].clone())
    tgt_pos = snap["joint_pos"].clone() if use_pos_as_target else snap["joint_pos_target"].clone()
    robot.set_joint_position_target(tgt_pos)
    if "joint_vel_target" in snap and hasattr(robot, "set_joint_velocity_target"):
        robot.set_joint_velocity_target(snap["joint_vel_target"].clone())
    if "joint_effort_target" in snap and hasattr(robot, "set_joint_effort_target"):
        robot.set_joint_effort_target(snap["joint_effort_target"].clone())
    robot.write_data_to_sim()
    robot.update(sim_dt)


def _read_gen_vel(robot: Any) -> torch.Tensor:
    """Concatenate [root_lin_vel_w(3), root_ang_vel_w(3), joint_vel(ndof)] as (nv,) tensor."""
    return torch.cat(
        [
            robot.data.root_lin_vel_w[0],
            robot.data.root_ang_vel_w[0],
            robot.data.joint_vel[0],
        ],
        dim=-1,
    ).clone()


def run_isaac_force_and_dynamics_audit(
    checkpoint: Path,
    output_dir: Path,
    physics_dt: float = 0.000625,
    seed: int = 42,
    device: str = "cuda:0",
    headless: bool = True,
) -> Dict[str, Any]:
    req_dt = validate_dt(physics_dt)
    out_dir = output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in (REPO_ROOT / "src", REPO_ROOT / "script"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=headless, device=device)
    simulation_app = app_launcher.app
    env: Any = None
    sim_ref: Any = None

    try:
        import isaaclab_tasks  # noqa: F401
        from g1_baseline import configure_forward_replay, make_env
        from gain_run import restore_configs

        cfg, agent = restore_configs(checkpoint.expanduser().resolve())
        configure_forward_replay(cfg, 1.0, 1.0)
        cfg.sim.dt = req_dt
        cfg.decimation = int(round(0.020 / req_dt))
        cfg.sim.render_interval = cfg.decimation
        if hasattr(cfg.scene, "terrain"):
            cfg.scene.terrain = None
        if hasattr(cfg, "curriculum") and hasattr(cfg.curriculum, "terrain_levels"):
            cfg.curriculum.terrain_levels = None

        ns = argparse.Namespace(
            task="G1-Gain-Flat-v0",
            num_envs=1,
            seed=seed,
            device=device,
            headless=headless,
            disable_fabric=False,
            video=False,
        )
        # Preserve task name from agent/cfg if available
        if hasattr(agent, "experiment_name"):
            pass
        env = make_env(ns, cfg, agent)
        unwrapped = env.unwrapped
        sim_ref = unwrapped.sim
        sim_ref._disable_app_control_on_stop_handle = True
        _disable_ground_plane_colliders("/World/ground")

        sim_dt = float(sim_ref.get_physics_dt())
        scene = unwrapped.scene
        robot = scene["robot"]
        orig_sensor = scene.sensors["contact_forces"]
        left_bid = robot.body_names.index(FOOT_BODY_NAMES[0])
        right_bid = robot.body_names.index(FOOT_BODY_NAMES[1])
        foot_sensor_ids = [orig_sensor.body_names.index(n) for n in FOOT_BODY_NAMES]

        env.reset()
        # Give the robot a slight initial tilt & non-zero joint state so body != world frame!
        snap0 = _snapshot_g1_state(robot)
        # Rotate root slightly by (roll=0.15, pitch=0.20, yaw=0.45 rad) to strictly test frame transforms
        r_a, p_a, y_a = 0.15, 0.20, 0.45
        cr, sr = np.cos(0.5 * r_a), np.sin(0.5 * r_a)
        cp, sp = np.cos(0.5 * p_a), np.sin(0.5 * p_a)
        cy, sy = np.cos(0.5 * y_a), np.sin(0.5 * y_a)
        q_tilt = torch.tensor(
            [[cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]],
            dtype=torch.float32,
            device=robot.device,
        )
        snap0["root_pose"][:, 3:7] = q_tilt
        snap0["root_pose"][:, 2] = 0.85
        snap0["root_vel"].zero_()
        snap0["joint_vel"].zero_()
        snap0["joint_pos_target"] = snap0["joint_pos"].clone()
        if "joint_vel_target" in snap0:
            snap0["joint_vel_target"].zero_()
        if "joint_effort_target" in snap0:
            snap0["joint_effort_target"].zero_()
        _restore_g1_state(robot, snap0, sim_dt)

        # ------------------------------------------------------------------
        # Audit 1: Isaac PhysX Dynamics APIs (M, J, Gravity, Coriolis, PD, Limits)
        # ------------------------------------------------------------------
        pv = robot.root_physx_view
        dyn_audit: Dict[str, Any] = {
            "num_bodies": int(robot.num_bodies),
            "num_joints": int(robot.num_joints),
            "is_fixed_base": bool(robot.is_fixed_base),
            "sim_dt_s": sim_dt,
            "left_foot_body_id": left_bid,
            "right_foot_body_id": right_bid,
            "foot_body_names": list(FOOT_BODY_NAMES),
            "available_physx_methods": [
                m for m in (
                    "get_generalized_mass_matrices",
                    "get_jacobians",
                    "get_gravity_compensation_forces",
                    "get_coriolis_and_centrifugal_compensation_forces",
                    "get_masses",
                    "get_inertias",
                    "get_coms",
                    "get_dof_stiffnesses",
                    "get_dof_dampings",
                    "get_dof_armatures",
                    "get_dof_limits",
                )
                if hasattr(pv, m)
            ],
        }

        M_all = pv.get_generalized_mass_matrices()  # (1, nv, nv)
        J_all = pv.get_jacobians()                  # (1, num_bodies or num_bodies-1, 6, nv)
        M0 = M_all[0].to(torch.float64)
        sym_err = float(torch.max(torch.abs(M0 - M0.T)).item())
        evals = torch.linalg.eigvalsh(0.5 * (M0 + M0.T))
        dyn_audit["mass_matrix"] = {
            "shape": list(M_all.shape),
            "dtype": str(M_all.dtype),
            "symmetry_max_err": sym_err,
            "min_eigval": float(evals[0].item()),
            "max_eigval": float(evals[-1].item()),
            "cond_number": float((evals[-1] / torch.clamp_min(evals[0], 1e-15)).item()),
            "is_spd": bool(evals[0].item() > 0.0),
            "top_left_6x6_diag": [float(M0[i, i].item()) for i in range(6)],
            "total_mass_from_M00": float(M0[0, 0].item()),
            "sum_body_masses": float(pv.get_masses()[0].sum().item()) if hasattr(pv, "get_masses") else None,
        }
        dyn_audit["jacobians"] = {
            "shape": list(J_all.shape),
            "dtype": str(J_all.dtype),
            "body_axis_equals_num_bodies": bool(J_all.shape[1] == robot.num_bodies),
            "body_axis_equals_num_bodies_minus_1": bool(J_all.shape[1] == robot.num_bodies - 1),
        }

        # Determine Jacobian index for left_ankle_roll_link
        jac_idx_L = left_bid if J_all.shape[1] == robot.num_bodies else left_bid - 1
        J_L = J_all[0, jac_idx_L].to(torch.float64)  # (6, nv)

        # Check gravity & Coriolis APIs
        if hasattr(pv, "get_gravity_compensation_forces"):
            g_comp = pv.get_gravity_compensation_forces()[0]
            dyn_audit["gravity_comp"] = {
                "available": True,
                "shape": list(g_comp.shape),
                "first_6": [float(x) for x in g_comp[:6].tolist()],
            }
        else:
            dyn_audit["gravity_comp"] = {"available": False}

        if hasattr(pv, "get_coriolis_and_centrifugal_compensation_forces"):
            c_comp = pv.get_coriolis_and_centrifugal_compensation_forces()[0]
            dyn_audit["coriolis_comp"] = {
                "available": True,
                "shape": list(c_comp.shape),
                "max_abs_at_rest": float(torch.max(torch.abs(c_comp)).item()),
            }
        else:
            dyn_audit["coriolis_comp"] = {"available": False}

        # Check PD damping & armature & limits
        kd_joint = robot.data.joint_damping[0] if hasattr(robot.data, "joint_damping") else torch.zeros(robot.num_joints, device=robot.device)
        kp_joint = robot.data.joint_stiffness[0] if hasattr(robot.data, "joint_stiffness") else torch.zeros(robot.num_joints, device=robot.device)
        arm_joint = pv.get_dof_armatures()[0].to(robot.device) if hasattr(pv, "get_dof_armatures") else torch.zeros(robot.num_joints, device=robot.device)
        kd_full = torch.cat([torch.zeros(6, device=robot.device, dtype=kd_joint.dtype), kd_joint], dim=0)
        kp_full = torch.cat([torch.zeros(6, device=robot.device, dtype=kp_joint.dtype), kp_joint], dim=0)
        arm_full = torch.cat([torch.zeros(6, device=robot.device, dtype=arm_joint.dtype), arm_joint], dim=0)
        # Note: Check if PhysX M already includes armature or excludes it!
        M_joint_diag_min = float(torch.diagonal(M0)[6:].min().item())
        dyn_audit["actuators_and_limits"] = {
            "kp_min_max": [float(kp_joint.min().item()), float(kp_joint.max().item())],
            "kd_min_max": [float(kd_joint.min().item()), float(kd_joint.max().item())],
            "armature_min_max": [float(arm_joint.min().item()), float(arm_joint.max().item())],
            "M_joint_diag_min": M_joint_diag_min,
            "M_excludes_armature_inferred": bool(M_joint_diag_min < float(arm_joint.min().item()) * 0.5),
            "joint_pos_limits_shape": list(robot.data.soft_joint_pos_limits.shape) if hasattr(robot.data, "soft_joint_pos_limits") else None,
        }

        # ------------------------------------------------------------------
        # Audit 2: Zero-Force Control (2 substeps)
        # ------------------------------------------------------------------
        def _run_2substeps(
            step0_wrench_fn: Optional[Any],
            step1_clear: bool = True,
        ) -> Dict[str, Any]:
            _restore_g1_state(robot, snap0, sim_dt)
            v_init = _read_gen_vel(robot)
            f_lin0 = robot.data.body_com_lin_vel_w[0, left_bid].clone()
            f_ang0 = robot.data.body_com_ang_vel_w[0, left_bid].clone()
            f_q0 = robot.data.body_link_quat_w[0, left_bid].clone()
            f_com0 = robot.data.body_com_pos_w[0, left_bid].clone()
            f_link0 = robot.data.body_link_pos_w[0, left_bid].clone()

            if step0_wrench_fn is not None:
                step0_wrench_fn(f_q0, f_com0, f_link0)
            scene.write_data_to_sim()
            torch.cuda.synchronize()
            sim_ref.step(render=False)
            torch.cuda.synchronize()
            scene.update(sim_dt)

            v_after0 = _read_gen_vel(robot)
            f_lin1 = robot.data.body_com_lin_vel_w[0, left_bid].clone()
            f_ang1 = robot.data.body_com_ang_vel_w[0, left_bid].clone()
            orig_f_max0 = float(torch.linalg.norm(orig_sensor.data.net_forces_w[0, foot_sensor_ids], dim=-1).max().item())

            if step1_clear:
                zeros = torch.zeros_like(robot._external_force_b)
                robot.set_external_force_and_torque(zeros, zeros, is_global=False)
            scene.write_data_to_sim()
            torch.cuda.synchronize()
            sim_ref.step(render=False)
            torch.cuda.synchronize()
            scene.update(sim_dt)

            v_after1 = _read_gen_vel(robot)
            f_lin2 = robot.data.body_com_lin_vel_w[0, left_bid].clone()
            f_ang2 = robot.data.body_com_ang_vel_w[0, left_bid].clone()
            return {
                "v_init": v_init,
                "v_after0": v_after0,
                "v_after1": v_after1,
                "f_lin0": f_lin0,
                "f_lin1": f_lin1,
                "f_lin2": f_lin2,
                "f_ang0": f_ang0,
                "f_ang1": f_ang1,
                "f_ang2": f_ang2,
                "orig_sensor_foot_force_max_N": orig_f_max0,
            }

        res_zero = _run_2substeps(None, step1_clear=True)

        # ------------------------------------------------------------------
        # Audit 3: Known World Force & Torque via Body Frame (is_global=False) vs Global (is_global=True)
        # ------------------------------------------------------------------
        F_test_w = torch.tensor([25.0, -18.0, 120.0], dtype=torch.float32, device=robot.device)
        tau_test_w = torch.tensor([4.0, -3.0, 2.0], dtype=torch.float32, device=robot.device)
        w6_test = torch.cat([F_test_w, tau_test_w], dim=0)

        def _apply_local(f_q0: torch.Tensor, f_com0: torch.Tensor, f_link0: torch.Tensor) -> None:
            fb, tb = world_wrench_to_body_frame(F_test_w[None, None, :], tau_test_w[None, None, :], f_q0[None, None, :])
            robot.set_external_force_and_torque(fb, tb, body_ids=[left_bid], is_global=False)

        res_local = _run_2substeps(_apply_local, step1_clear=True)

        global_supported = True
        global_err_msg = None
        res_global = None
        try:
            def _apply_global(f_q0: torch.Tensor, f_com0: torch.Tensor, f_link0: torch.Tensor) -> None:
                robot.set_external_force_and_torque(
                    F_test_w[None, None, :], tau_test_w[None, None, :], body_ids=[left_bid], is_global=True
                )

            res_global = _run_2substeps(_apply_global, step1_clear=True)
        except Exception as exc:
            global_supported = False
            global_err_msg = str(exc)

        # Compare local vs global
        local_vs_global = {"global_supported": global_supported, "error": global_err_msg}
        if res_global is not None:
            dv_lg = float(torch.max(torch.abs(res_local["v_after0"] - res_global["v_after0"])).item())
            dfl_lg = float(torch.max(torch.abs(res_local["f_lin1"] - res_global["f_lin1"])).item())
            dfa_lg = float(torch.max(torch.abs(res_local["f_ang1"] - res_global["f_ang1"])).item())
            local_vs_global.update(
                {
                    "max_gen_vel_diff": dv_lg,
                    "max_foot_lin_vel_diff_mps": dfl_lg,
                    "max_foot_ang_vel_diff_radps": dfa_lg,
                    "frame_equivalent": bool(dv_lg < 1e-4 and dfl_lg < 1e-4 and dfa_lg < 1e-4),
                }
            )

        # Quantify step-0 response vs Isaac M^{-1} J^T w prediction (testing bare M, M+hKd, and M+arm+hKd+h^2Kp!)
        dv_actual_s0 = (res_local["v_after0"] - res_zero["v_after0"]).to(torch.float64)
        pred_s0 = compute_linear_response_prediction(
            M0, J_L, w6_test, sim_dt, kd_diag=kd_full, kp_diag=kp_full, armature_diag=arm_full
        )
        err_bare_rel = float(
            torch.linalg.norm(dv_actual_s0 - pred_s0["dv_bare"]) / torch.clamp_min(torch.linalg.norm(dv_actual_s0), 1e-12)
        )
        err_kd_rel = float(
            torch.linalg.norm(dv_actual_s0 - pred_s0["dv_with_kd"]) / torch.clamp_min(torch.linalg.norm(dv_actual_s0), 1e-12)
        )
        err_arm_kd_kp_rel = float(
            torch.linalg.norm(dv_actual_s0 - pred_s0["dv_with_arm_kd_kp"])
            / torch.clamp_min(torch.linalg.norm(dv_actual_s0), 1e-12)
        )
        dfoot_actual_s0 = torch.cat(
            [res_local["f_lin1"] - res_zero["f_lin1"], res_local["f_ang1"] - res_zero["f_ang1"]], dim=0
        ).to(torch.float64)
        dfoot_err_kd_rel = float(
            torch.linalg.norm(dfoot_actual_s0 - pred_s0["dfoot_with_kd"])
            / torch.clamp_min(torch.linalg.norm(dfoot_actual_s0), 1e-12)
        )
        dfoot_err_arm_kd_kp_rel = float(
            torch.linalg.norm(dfoot_actual_s0 - pred_s0["dfoot_with_arm_kd_kp"])
            / torch.clamp_min(torch.linalg.norm(dfoot_actual_s0), 1e-12)
        )

        # Check floating-base angular velocity order: does J_L[:, 3:6] correspond to world ang_vel or body ang_vel?
        from .batched_foot import quat_wxyz_to_rotmat
        R_root0 = quat_wxyz_to_rotmat(snap0["root_pose"][0, 3:7].to(torch.float64))
        dw_root_w = dv_actual_s0[3:6]
        dw_root_b = R_root0.T @ dw_root_w
        dw_pred = pred_s0["dv_with_arm_kd_kp"][3:6]
        err_root_ang_world = float(torch.linalg.norm(dw_root_w - dw_pred).item())
        err_root_ang_body = float(torch.linalg.norm(dw_root_b - dw_pred).item())

        # Same-state step-1 clearing check: snapshot state AFTER step 0 (post-force), then compare
        # (A) cleared wrench vs (B) freshly zeroed wrench from that EXACT same post-step-0 state!
        _restore_g1_state(robot, snap0, sim_dt)
        _apply_local(
            robot.data.body_link_quat_w[0, left_bid].clone(),
            robot.data.body_com_pos_w[0, left_bid].clone(),
            robot.data.body_link_pos_w[0, left_bid].clone(),
        )
        scene.write_data_to_sim()
        sim_ref.step(render=False)
        scene.update(sim_dt)
        snap_after_s0 = _snapshot_g1_state(robot)
        # Path A: clear via set_external_force_and_torque(0, 0) without resetting robot
        zeros_buf = torch.zeros_like(robot._external_force_b)
        robot.set_external_force_and_torque(zeros_buf, zeros_buf, is_global=False)
        buf_max_after_clear = float(
            max(robot._external_force_b.abs().max().item(), robot._external_torque_b.abs().max().item())
        )
        scene.write_data_to_sim()
        sim_ref.step(render=False)
        scene.update(sim_dt)
        v_s1_cleared_direct = _read_gen_vel(robot)

        # Path B: restore exact snap_after_s0 with fresh robot.reset(), IDENTICAL joint targets, & explicit zero wrench
        _restore_g1_state(robot, snap_after_s0, sim_dt, use_pos_as_target=False)
        restore_q_err = float(torch.max(torch.abs(robot.data.joint_pos - snap_after_s0["joint_pos"])).item())
        restore_qtgt_err = float(torch.max(torch.abs(robot.data.joint_pos_target - snap_after_s0["joint_pos_target"])).item())
        scene.write_data_to_sim()
        sim_ref.step(render=False)
        scene.update(sim_dt)
        v_s1_fresh_zero = _read_gen_vel(robot)
        same_state_clear_dv_diff = float(torch.max(torch.abs(v_s1_cleared_direct - v_s1_fresh_zero)).item())

        # Path C (identical step-0 control): run from snap0 again, clear by directly zeroing buffers
        _restore_g1_state(robot, snap0, sim_dt)
        _apply_local(
            robot.data.body_link_quat_w[0, left_bid].clone(),
            robot.data.body_com_pos_w[0, left_bid].clone(),
            robot.data.body_link_pos_w[0, left_bid].clone(),
        )
        scene.write_data_to_sim()
        sim_ref.step(render=False)
        scene.update(sim_dt)
        robot._external_force_b.zero_()
        robot._external_torque_b.zero_()
        robot.has_external_wrench = False
        scene.write_data_to_sim()
        sim_ref.step(render=False)
        scene.update(sim_dt)
        v_s1_explicit_buf_zero = _read_gen_vel(robot)
        api_clear_vs_buf_zero_dv_diff = float(torch.max(torch.abs(v_s1_cleared_direct - v_s1_explicit_buf_zero)).item())

        # Check clearing on step 1: compare cleared step-1 acceleration against held-force step-1 AND
        # verify root linear momentum conservation on step 1 when force is cleared!
        res_not_cleared = _run_2substeps(_apply_local, step1_clear=False)
        dv_step1_cleared = (res_local["v_after1"] - res_local["v_after0"]) - (res_zero["v_after1"] - res_zero["v_after0"])
        dv_step1_held = (res_not_cleared["v_after1"] - res_not_cleared["v_after0"]) - (res_zero["v_after1"] - res_zero["v_after0"])
        clear_ratio = float(
            torch.linalg.norm(dv_step1_cleared) / torch.clamp_min(torch.linalg.norm(dv_step1_held), 1e-12)
        )
        dp_total_step0_N = (M0[:3, :] @ dv_actual_s0) / sim_dt
        dp_total_step1_cleared_N = (M0[:3, :] @ dv_step1_cleared.to(torch.float64)) / sim_dt
        dp_total_step1_held_N = (M0[:3, :] @ dv_step1_held.to(torch.float64)) / sim_dt

        # ------------------------------------------------------------------
        # Audit 4: COM Torque / Eccentric Lever Arm Check
        # ------------------------------------------------------------------
        F_pure_z = torch.tensor([0.0, 0.0, 100.0], dtype=torch.float32, device=robot.device)
        tau_zero = torch.zeros(3, dtype=torch.float32, device=robot.device)

        def _apply_com_pure(f_q0: torch.Tensor, f_com0: torch.Tensor, f_link0: torch.Tensor) -> None:
            fb, tb = world_wrench_to_body_frame(F_pure_z[None, None, :], tau_zero[None, None, :], f_q0[None, None, :])
            robot.set_external_force_and_torque(fb, tb, body_ids=[left_bid], is_global=False)

        ecc_tau_holder: Dict[str, torch.Tensor] = {}

        def _apply_eccentric_toe(f_q0: torch.Tensor, f_com0: torch.Tensor, f_link0: torch.Tensor) -> None:
            R_f = quat_wxyz_to_rotmat(f_q0)
            r_toe_w = f_com0 + R_f @ torch.tensor([0.10, 0.0, 0.0], dtype=torch.float32, device=robot.device)
            tau_ecc_w = compute_eccentric_torque_w(r_toe_w, f_com0, F_pure_z)
            ecc_tau_holder["tau_ecc_w"] = tau_ecc_w.clone()
            fb, tb = world_wrench_to_body_frame(F_pure_z[None, None, :], tau_ecc_w[None, None, :], f_q0[None, None, :])
            robot.set_external_force_and_torque(fb, tb, body_ids=[left_bid], is_global=False)

        res_com = _run_2substeps(_apply_com_pure, step1_clear=True)
        res_ecc = _run_2substeps(_apply_eccentric_toe, step1_clear=True)
        dw_foot_ecc_diff = (res_ecc["f_ang1"] - res_com["f_ang1"]).to(torch.float64)
        pred_ecc_only = compute_linear_response_prediction(
            M0,
            J_L,
            torch.cat([torch.zeros(3, device=robot.device), ecc_tau_holder["tau_ecc_w"]], dim=0),
            sim_dt,
            kd_diag=kd_full,
            kp_diag=kp_full,
            armature_diag=arm_full,
        )
        ecc_ang_err_rel_kd = float(
            torch.linalg.norm(dw_foot_ecc_diff - pred_ecc_only["dfoot_with_kd"][3:6])
            / torch.clamp_min(torch.linalg.norm(dw_foot_ecc_diff), 1e-12)
        )
        ecc_ang_err_rel_full = float(
            torch.linalg.norm(dw_foot_ecc_diff - pred_ecc_only["dfoot_with_arm_kd_kp"][3:6])
            / torch.clamp_min(torch.linalg.norm(dw_foot_ecc_diff), 1e-12)
        )

        physics_passed = bool(
            res_zero["orig_sensor_foot_force_max_N"] == 0.0
            and local_vs_global.get("frame_equivalent", False)
            and same_state_clear_dv_diff < 1e-5
            and buf_max_after_clear == 0.0
            and float(torch.linalg.norm(dp_total_step1_cleared_N).item()) < 1.0
            and err_arm_kd_kp_rel < 0.05
            and ecc_ang_err_rel_full < 0.05
        )
        report = {
            "ok": True,
            "physics_passed": physics_passed,
            "checkpoint": str(checkpoint),
            "seed": seed,
            "physics_dt_s": sim_dt,
            "zero_floor_orig_sensor_max_N": res_zero["orig_sensor_foot_force_max_N"],
            "dynamics_audit": dyn_audit,
            "frame_local_vs_global": local_vs_global,
            "floating_base_ang_vel_order": {
                "err_if_world_frame": err_root_ang_world,
                "err_if_body_frame": err_root_ang_body,
                "reliable_inference": bool(min(err_root_ang_world, err_root_ang_body) < 0.05 * max(float(torch.linalg.norm(dw_root_w).item()), 1e-6)),
                "inferred_frame": (
                    "world" if err_root_ang_world < err_root_ang_body else "body"
                ) if min(err_root_ang_world, err_root_ang_body) < 0.05 * max(float(torch.linalg.norm(dw_root_w).item()), 1e-6) else "inconclusive",
            },
            "step0_linear_response_vs_M_inv_JT_w": {
                "dv_actual_norm": float(torch.linalg.norm(dv_actual_s0).item()),
                "rel_err_vs_bare_M": err_bare_rel,
                "rel_err_vs_M_plus_hKd": err_kd_rel,
                "rel_err_vs_M_plus_arm_hKd_h2Kp": err_arm_kd_kp_rel,
                "foot_6d_rel_err_vs_M_plus_hKd": dfoot_err_kd_rel,
                "foot_6d_rel_err_vs_M_plus_arm_hKd_h2Kp": dfoot_err_arm_kd_kp_rel,
                "dfoot_actual_6d": [float(x) for x in dfoot_actual_s0.tolist()],
                "dfoot_pred_arm_kd_kp_6d": [float(x) for x in pred_s0["dfoot_with_arm_kd_kp"].tolist()],
                "applied_force_w_N": [float(x) for x in F_test_w.tolist()],
                "measured_total_momentum_rate_step0_N": [float(x) for x in dp_total_step0_N.tolist()],
            },
            "clearing_and_single_update_check": {
                "buf_max_after_clear": buf_max_after_clear,
                "restore_joint_pos_err": restore_q_err,
                "restore_joint_pos_target_err": restore_qtgt_err,
                "same_state_step1_clear_vs_fresh_zero_max_dv_diff": same_state_clear_dv_diff,
                "api_clear_vs_explicit_buf_zero_max_dv_diff": api_clear_vs_buf_zero_dv_diff,
                "step1_cleared_dv_norm": float(torch.linalg.norm(dv_step1_cleared).item()),
                "step1_held_dv_norm": float(torch.linalg.norm(dv_step1_held).item()),
                "cleared_to_held_ratio": clear_ratio,
                "step0_net_ext_force_from_momentum_N": [float(x) for x in dp_total_step0_N.tolist()],
                "step1_cleared_net_ext_force_from_momentum_N": [float(x) for x in dp_total_step1_cleared_N.tolist()],
                "step1_held_net_ext_force_from_momentum_N": [float(x) for x in dp_total_step1_held_N.tolist()],
                "step1_cleared_residual_force_norm_N": float(torch.linalg.norm(dp_total_step1_cleared_N).item()),
                "clear_passed": bool(
                    same_state_clear_dv_diff < 1e-5
                    and buf_max_after_clear == 0.0
                    and float(torch.linalg.norm(dp_total_step1_cleared_N).item()) < 1.0
                ),
            },
            "com_eccentric_torque_check": {
                "tau_ecc_w_Nm": [float(x) for x in ecc_tau_holder["tau_ecc_w"].tolist()],
                "dw_foot_ecc_minus_com_radps": [float(x) for x in dw_foot_ecc_diff.tolist()],
                "dw_foot_pred_arm_kd_kp_radps": [float(x) for x in pred_ecc_only["dfoot_with_arm_kd_kp"][3:6].tolist()],
                "rel_err_vs_M_plus_hKd": ecc_ang_err_rel_kd,
                "rel_err_vs_M_plus_arm_hKd_h2Kp": ecc_ang_err_rel_full,
                "passed": bool(ecc_ang_err_rel_full < 0.05),
            },
        }
        out_json = out_dir / "isaac_force_verify.json"
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[M3.9 Isaac Force Audit] Complete! Saved to {out_json}", flush=True)
        return report
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        safe_close_sim_and_app(sim_ref, simulation_app)


def main() -> None:
    parser = argparse.ArgumentParser(description="M3.9 Isaac Lab G1 synchronous external force & dynamics audit.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--physics-dt", type=float, default=0.000625)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--headless", action="store_true", default=True)
    args = parser.parse_args()
    run_isaac_force_and_dynamics_audit(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        physics_dt=args.physics_dt,
        seed=args.seed,
        device=args.device,
        headless=args.headless,
    )


if __name__ == "__main__":
    main()
