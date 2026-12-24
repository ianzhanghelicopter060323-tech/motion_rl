"""M2-A: Real Isaac Lab GPU-backend groundless rigid-body external wrench probe.

Runs 6 quantitative physics checks on a known-mass/inertia cuboid in Isaac Lab v2.3.0
with NO ground plane (virtual mud surface z=0):
  1. free_fall_pass_through: zero wrench passes freely through z=0 (no hidden rigid support).
  2. vertical_const_force: known vertical force Fz -> exact dv_z and linear momentum impulse.
  3. eccentric_force_and_torque: off-COM force mapped to (F_b, tau_b) -> exact linear & angular momentum.
  4. rotated_frame_consistency: rotated body (90 deg yaw & 3D tilt) verifying body-frame (is_global=False)
     vs global-frame (is_global=True) equivalence and analytic dv_w / dw_w.
  5. clear_wrench_no_residual: clearing wrench on step 2 leaves zero residual force/torque.
  6. multi_env_isolation: 4 parallel envs with distinct wrenches match independent analytic expectations.

Launched via:
    bash lets_go.sh -- bash script/probe_g1_mud.sh --stage a --output-dir <new_dir>
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from .wrench_utils import (
    box_principal_inertia,
    compute_eccentric_torque_w,
    expected_angular_velocity_delta,
    expected_linear_velocity_delta,
    validate_fresh_output_dir,
    world_angular_momentum,
    world_wrench_to_body_frame,
)

# Cuboid physical parameters (SI)
BOX_SIZE_M: Tuple[float, float, float] = (0.20, 0.10, 0.04)
BOX_MASS_KG: float = 2.0
GRAVITY_Z: float = -9.81
DT_S: float = 0.005
FREE_FALL_DURATION_S: float = 0.20


def validate_dt(dt: float) -> float:
    val = float(dt)
    if not math.isfinite(val) or val <= 0.0 or val > 0.1:
        raise ValueError(f"Physics dt must be finite and in (0, 0.1] s, got {dt}")
    return val


def compute_free_fall_steps(dt: float, duration_s: float = FREE_FALL_DURATION_S) -> int:
    valid_dt = validate_dt(dt)
    return max(1, int(round(float(duration_s) / valid_dt)))


def safe_close_sim_and_app(sim: Any, simulation_app: Any) -> None:
    """Safely detach SimulationContext stop callbacks (IsaacLab v2.3.0) before closing Kit app."""
    if sim is not None:
        try:
            sim._disable_app_control_on_stop_handle = True
        except Exception:
            pass
        try:
            if not sim.has_gui():
                sim.stop()
        except Exception:
            pass
        try:
            sim.clear_all_callbacks()
        except Exception:
            pass
        try:
            sim.clear_instance()
        except Exception:
            pass
    if simulation_app is not None:
        simulation_app.close()


def _euler_xyz_quat_wxyz(roll: float, pitch: float, yaw: float, device: torch.device) -> torch.Tensor:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return torch.tensor([w, x, y, z], dtype=torch.float32, device=device)


def _reset_boxes(
    box: Any,
    origins: torch.Tensor,
    z_height: float = 0.02,
    quat_wxyz: Optional[torch.Tensor] = None,
    sim_dt: float = DT_S,
) -> None:
    """Reset all rigid boxes to zero velocity, zero external wrench, and specified pose."""
    num_envs = origins.shape[0]
    device = origins.device
    pose = torch.zeros((num_envs, 7), dtype=torch.float32, device=device)
    pose[:, :3] = origins
    pose[:, 2] += float(z_height)
    if quat_wxyz is None:
        pose[:, 3] = 1.0
    elif quat_wxyz.ndim == 1:
        pose[:, 3:7] = quat_wxyz.unsqueeze(0).expand(num_envs, 4)
    else:
        pose[:, 3:7] = quat_wxyz
    vel = torch.zeros((num_envs, 6), dtype=torch.float32, device=device)

    box.reset()
    zeros = torch.zeros((num_envs, 1, 3), dtype=torch.float32, device=device)
    box.set_external_force_and_torque(zeros, zeros, is_global=False)
    box.write_root_pose_to_sim(pose)
    box.write_root_velocity_to_sim(vel)
    box.write_data_to_sim()
    box.update(sim_dt)


def run_probe_a(
    output_dir: Path,
    device: str = "cuda:0",
    headless: bool = True,
    dt: float = DT_S,
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    valid_dt = validate_dt(dt)
    out_dir = validate_fresh_output_dir(output_dir, allow_overwrite=allow_overwrite)

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=headless, device=device)
    simulation_app = app_launcher.app
    sim: Any = None

    try:
        import isaacsim.core.utils.prims as prim_utils
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObject, RigidObjectCfg
        from isaaclab.sim import SimulationCfg, SimulationContext

        sim_cfg = SimulationCfg(
            dt=valid_dt,
            device=device,
            gravity=(0.0, 0.0, GRAVITY_Z),
        )
        sim = SimulationContext(sim_cfg)
        sim._disable_app_control_on_stop_handle = True

        # NO GroundPlaneCfg -> true groundless space (virtual mud surface z=0)
        num_envs = 4
        origins_list = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [2.0, 2.0, 0.0],
        ]
        for i, orig in enumerate(origins_list):
            prim_utils.create_prim(f"/World/Origin{i}", "Xform", translation=orig)

        box_cfg = RigidObjectCfg(
            prim_path="/World/Origin.*/Box",
            spawn=sim_utils.CuboidCfg(
                size=BOX_SIZE_M,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    linear_damping=0.0,
                    angular_damping=0.0,
                    disable_gravity=False,
                    max_depenetration_velocity=10.0,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=BOX_MASS_KG),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.02)),
        )
        box = RigidObject(cfg=box_cfg)
        sim.reset()

        sim_dt = float(sim.get_physics_dt())
        torch_dev = torch.device(box.device)
        origins = torch.tensor(origins_list, dtype=torch.float32, device=torch_dev)
        g_vec = torch.tensor([0.0, 0.0, GRAVITY_Z], dtype=torch.float32, device=torch_dev)

        # Query PhysX registered mass & inertia
        physx_masses = box.root_physx_view.get_masses().to(torch_dev).reshape(-1)
        physx_inertias = box.root_physx_view.get_inertias().to(torch_dev).reshape(num_envs, 3, 3)
        analytic_I = torch.tensor(box_principal_inertia(BOX_MASS_KG, *BOX_SIZE_M), dtype=torch.float32, device=torch_dev)
        meas_mass = float(physx_masses[0].item())
        meas_I_diag = torch.diagonal(physx_inertias[0], dim1=-2, dim2=-1)

        checks: Dict[str, Any] = {}

        # ------------------------------------------------------------------
        # 1. Free-fall pass-through virtual mud surface z=0 (fixed 0.20 s)
        # ------------------------------------------------------------------
        _reset_boxes(box, origins, z_height=0.02, sim_dt=sim_dt)
        n_fall = compute_free_fall_steps(sim_dt, FREE_FALL_DURATION_S)
        fall_time_s = n_fall * sim_dt
        v0 = box.data.root_lin_vel_w.clone()
        for _ in range(n_fall):
            box.write_data_to_sim()
            sim.step(render=False)
            box.update(sim_dt)
        v1 = box.data.root_lin_vel_w.clone()
        p1 = box.data.root_pos_w.clone()
        w1 = box.data.root_ang_vel_w.clone()
        exp_vz = GRAVITY_Z * fall_time_s
        vz_err = float(torch.max(torch.abs(v1[:, 2] - exp_vz)).item())
        ang_err = float(torch.max(torch.abs(w1)).item())
        z_final = float(p1[0, 2].item())
        passed_1 = (z_final < -0.10) and (vz_err < 1e-3) and (ang_err < 1e-4)
        checks["free_fall_pass_through"] = {
            "passed": passed_1,
            "steps": n_fall,
            "physical_duration_s": round(fall_time_s, 6),
            "z_start_m": 0.02,
            "z_final_m": round(z_final, 6),
            "vz_expected_mps": round(exp_vz, 6),
            "vz_measured_mps": round(float(v1[0, 2].item()), 6),
            "max_vz_err_mps": vz_err,
            "max_ang_vel_err_radps": ang_err,
        }

        # ------------------------------------------------------------------
        # 2. Vertical constant force Fz = +30.0 N (10 steps)
        # ------------------------------------------------------------------
        _reset_boxes(box, origins, z_height=0.02, sim_dt=sim_dt)
        n_v = 10
        F_w = torch.zeros((num_envs, 1, 3), dtype=torch.float32, device=torch_dev)
        F_w[:, 0, 2] = 30.0
        tau_w = torch.zeros_like(F_w)
        q0 = box.data.root_quat_w.unsqueeze(1)
        F_b, tau_b = world_wrench_to_body_frame(F_w, tau_w, q0)
        box.set_external_force_and_torque(F_b, tau_b, is_global=False)
        for _ in range(n_v):
            box.write_data_to_sim()
            sim.step(render=False)
            box.update(sim_dt)
        v_meas = box.data.root_lin_vel_w.clone()
        w_meas = box.data.root_ang_vel_w.clone()
        dv_exp = expected_linear_velocity_delta(F_w[:, 0], meas_mass, g_vec, sim_dt) * n_v
        dv_err = float(torch.max(torch.abs(v_meas - dv_exp)).item())
        dp_exp_z = float((dv_exp[0, 2] * meas_mass).item())
        dp_meas_z = float((v_meas[0, 2] * meas_mass).item())
        w_err = float(torch.max(torch.abs(w_meas)).item())
        passed_2 = (dv_err < 1e-3) and (w_err < 1e-4)
        checks["vertical_const_force"] = {
            "passed": passed_2,
            "steps": n_v,
            "Fz_N": 30.0,
            "dv_expected_mps": [round(float(x), 6) for x in dv_exp[0].tolist()],
            "dv_measured_mps": [round(float(x), 6) for x in v_meas[0].tolist()],
            "momentum_z_expected_Ns": round(dp_exp_z, 6),
            "momentum_z_measured_Ns": round(dp_meas_z, 6),
            "max_dv_err_mps": dv_err,
            "max_ang_vel_err_radps": w_err,
        }

        # ------------------------------------------------------------------
        # 3. Eccentric force & torque about COM (1 step for exact small-angle check)
        # ------------------------------------------------------------------
        _reset_boxes(box, origins, z_height=0.02, sim_dt=sim_dt)
        com_w = box.data.root_com_pos_w.clone()
        r_off_w = torch.tensor([0.08, 0.0, 0.0], dtype=torch.float32, device=torch_dev).unsqueeze(0).expand(num_envs, 3)
        F_ecc_w = torch.tensor([0.0, 0.0, 20.0], dtype=torch.float32, device=torch_dev).unsqueeze(0).expand(num_envs, 3)
        tau_ecc_w = compute_eccentric_torque_w(com_w + r_off_w, com_w, F_ecc_w)  # (0, -1.6, 0)
        q0 = box.data.root_quat_w.clone()
        F_b, tau_b = world_wrench_to_body_frame(F_ecc_w.unsqueeze(1), tau_ecc_w.unsqueeze(1), q0.unsqueeze(1))
        box.set_external_force_and_torque(F_b, tau_b, is_global=False)
        box.write_data_to_sim()
        sim.step(render=False)
        box.update(sim_dt)
        v_meas = box.data.root_lin_vel_w.clone()
        w_meas = box.data.root_ang_vel_w.clone()
        dv_exp = expected_linear_velocity_delta(F_ecc_w, meas_mass, g_vec, sim_dt)
        dw_exp = expected_angular_velocity_delta(tau_ecc_w, q0, meas_I_diag, sim_dt)
        L_exp = tau_ecc_w * sim_dt
        L_meas = world_angular_momentum(w_meas, q0, meas_I_diag)
        dv_err = float(torch.max(torch.abs(v_meas - dv_exp)).item())
        dw_err = float(torch.max(torch.abs(w_meas - dw_exp)).item())
        dL_err = float(torch.max(torch.abs(L_meas - L_exp)).item())
        passed_3 = (dv_err < 1e-3) and (dw_err < 5e-3) and (dL_err < 1e-4)
        checks["eccentric_force_and_torque"] = {
            "passed": passed_3,
            "r_offset_w_m": [0.08, 0.0, 0.0],
            "F_w_N": [0.0, 0.0, 20.0],
            "tau_w_Nm": [round(float(x), 6) for x in tau_ecc_w[0].tolist()],
            "dv_expected_mps": [round(float(x), 6) for x in dv_exp[0].tolist()],
            "dv_measured_mps": [round(float(x), 6) for x in v_meas[0].tolist()],
            "dw_expected_radps": [round(float(x), 6) for x in dw_exp[0].tolist()],
            "dw_measured_radps": [round(float(x), 6) for x in w_meas[0].tolist()],
            "dL_expected_Nms": [round(float(x), 6) for x in L_exp[0].tolist()],
            "dL_measured_Nms": [round(float(x), 6) for x in L_meas[0].tolist()],
            "max_dv_err_mps": dv_err,
            "max_dw_err_radps": dw_err,
            "max_dL_err_Nms": dL_err,
        }

        # ------------------------------------------------------------------
        # 4. Rotated frame consistency (yaw=90 deg + 3D tilt, body vs global)
        # ------------------------------------------------------------------
        rot_results: Dict[str, Any] = {}
        rot_all_ok = True
        for rname, rpy in (
            ("yaw_90deg", (0.0, 0.0, math.pi / 2.0)),
            ("tilt_3d", (math.radians(15.0), math.radians(-20.0), math.radians(60.0))),
        ):
            q_rot = _euler_xyz_quat_wxyz(*rpy, device=torch_dev)
            F_test_w = torch.tensor([8.0, -6.0, 25.0], dtype=torch.float32, device=torch_dev).unsqueeze(0).expand(num_envs, 3)
            tau_test_w = torch.tensor([0.6, -0.9, 0.4], dtype=torch.float32, device=torch_dev).unsqueeze(0).expand(num_envs, 3)

            # Mode A: is_global=False with R^T transform
            _reset_boxes(box, origins, z_height=0.05, quat_wxyz=q_rot, sim_dt=sim_dt)
            q_actual = box.data.root_quat_w.clone()
            F_b, tau_b = world_wrench_to_body_frame(F_test_w.unsqueeze(1), tau_test_w.unsqueeze(1), q_actual.unsqueeze(1))
            box.set_external_force_and_torque(F_b, tau_b, is_global=False)
            box.write_data_to_sim()
            sim.step(render=False)
            box.update(sim_dt)
            v_local_mode = box.data.root_lin_vel_w.clone()
            w_local_mode = box.data.root_ang_vel_w.clone()

            # Mode B: is_global=True directly with world wrench
            _reset_boxes(box, origins, z_height=0.05, quat_wxyz=q_rot, sim_dt=sim_dt)
            box.set_external_force_and_torque(F_test_w.unsqueeze(1), tau_test_w.unsqueeze(1), is_global=True)
            box.write_data_to_sim()
            sim.step(render=False)
            box.update(sim_dt)
            v_global_mode = box.data.root_lin_vel_w.clone()
            w_global_mode = box.data.root_ang_vel_w.clone()

            # Restore is_global=False cleanly
            box.set_external_force_and_torque(
                torch.zeros((num_envs, 1, 3), dtype=torch.float32, device=torch_dev),
                torch.zeros((num_envs, 1, 3), dtype=torch.float32, device=torch_dev),
                is_global=False,
            )

            dv_exp = expected_linear_velocity_delta(F_test_w, meas_mass, g_vec, sim_dt)
            dw_exp = expected_angular_velocity_delta(tau_test_w, q_actual, meas_I_diag, sim_dt)
            err_v_loc = float(torch.max(torch.abs(v_local_mode - dv_exp)).item())
            err_w_loc = float(torch.max(torch.abs(w_local_mode - dw_exp)).item())
            err_v_glb = float(torch.max(torch.abs(v_global_mode - dv_exp)).item())
            err_w_glb = float(torch.max(torch.abs(w_global_mode - dw_exp)).item())
            err_v_diff = float(torch.max(torch.abs(v_local_mode - v_global_mode)).item())
            err_w_diff = float(torch.max(torch.abs(w_local_mode - w_global_mode)).item())
            ok = (
                err_v_loc < 1e-3 and err_w_loc < 5e-3
                and err_v_glb < 1e-3 and err_w_glb < 5e-3
                and err_v_diff < 1e-4 and err_w_diff < 1e-3
            )
            rot_all_ok = rot_all_ok and ok
            rot_results[rname] = {
                "passed": ok,
                "max_dv_err_body_mode_mps": err_v_loc,
                "max_dw_err_body_mode_radps": err_w_loc,
                "max_dv_err_global_mode_mps": err_v_glb,
                "max_dw_err_global_mode_radps": err_w_glb,
                "max_dv_body_vs_global_mps": err_v_diff,
                "max_dw_body_vs_global_radps": err_w_diff,
            }
        checks["rotated_frame_consistency"] = {"passed": rot_all_ok, "cases": rot_results}

        # ------------------------------------------------------------------
        # 5. Clear wrench -> zero residual on next step
        # ------------------------------------------------------------------
        _reset_boxes(box, origins, z_height=0.05, sim_dt=sim_dt)
        F_step1 = torch.zeros((num_envs, 1, 3), dtype=torch.float32, device=torch_dev)
        F_step1[:, 0, 2] = 40.0
        tau_step1 = torch.zeros((num_envs, 1, 3), dtype=torch.float32, device=torch_dev)
        tau_step1[:, 0, 1] = 2.0
        box.set_external_force_and_torque(F_step1, tau_step1, is_global=False)
        box.write_data_to_sim()
        sim.step(render=False)
        box.update(sim_dt)
        v_after_1 = box.data.root_lin_vel_w.clone()
        w_after_1 = box.data.root_ang_vel_w.clone()

        # Step 2: explicitly clear wrench
        zeros = torch.zeros((num_envs, 1, 3), dtype=torch.float32, device=torch_dev)
        box.set_external_force_and_torque(zeros, zeros, is_global=False)
        box.write_data_to_sim()
        sim.step(render=False)
        box.update(sim_dt)
        v_after_2 = box.data.root_lin_vel_w.clone()
        w_after_2 = box.data.root_ang_vel_w.clone()

        dv2_meas = v_after_2 - v_after_1
        dw2_meas = w_after_2 - w_after_1
        dv2_exp = g_vec.unsqueeze(0).expand(num_envs, 3) * sim_dt
        dv2_err = float(torch.max(torch.abs(dv2_meas - dv2_exp)).item())
        dw2_err = float(torch.max(torch.abs(dw2_meas)).item())
        passed_5 = (dv2_err < 1e-3) and (dw2_err < 5e-3)
        checks["clear_wrench_no_residual"] = {
            "passed": passed_5,
            "step2_dv_expected_mps": [round(float(x), 6) for x in dv2_exp[0].tolist()],
            "step2_dv_measured_mps": [round(float(x), 6) for x in dv2_meas[0].tolist()],
            "step2_max_dv_err_mps": dv2_err,
            "step2_max_dw_err_radps": dw2_err,
        }

        # ------------------------------------------------------------------
        # 6. Multi-env isolation (4 envs with 4 distinct wrenches)
        # ------------------------------------------------------------------
        _reset_boxes(box, origins, z_height=0.05, sim_dt=sim_dt)
        F_iso = torch.tensor([
            [0.0, 0.0, 0.0],                # env 0: free fall
            [0.0, 0.0, 30.0],               # env 1: vertical lift
            [0.0, 0.0, 0.0],                # env 2: pure yaw torque
            [10.0, 0.0, meas_mass * 9.81],  # env 3: hover +x thrust
        ], dtype=torch.float32, device=torch_dev)
        tau_iso = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.5],
            [0.0, 0.0, 0.0],
        ], dtype=torch.float32, device=torch_dev)
        q0 = box.data.root_quat_w.clone()
        F_b, tau_b = world_wrench_to_body_frame(F_iso.unsqueeze(1), tau_iso.unsqueeze(1), q0.unsqueeze(1))
        box.set_external_force_and_torque(F_b, tau_b, is_global=False)
        box.write_data_to_sim()
        sim.step(render=False)
        box.update(sim_dt)
        v_iso_meas = box.data.root_lin_vel_w.clone()
        w_iso_meas = box.data.root_ang_vel_w.clone()
        dv_iso_exp = expected_linear_velocity_delta(F_iso, meas_mass, g_vec, sim_dt)
        dw_iso_exp = expected_angular_velocity_delta(tau_iso, q0, meas_I_diag, sim_dt)
        iso_dv_err = float(torch.max(torch.abs(v_iso_meas - dv_iso_exp)).item())
        iso_dw_err = float(torch.max(torch.abs(w_iso_meas - dw_iso_exp)).item())
        passed_6 = (iso_dv_err < 1e-3) and (iso_dw_err < 5e-3)
        checks["multi_env_isolation"] = {
            "passed": passed_6,
            "num_envs": num_envs,
            "max_dv_err_mps": iso_dv_err,
            "max_dw_err_radps": iso_dw_err,
            "per_env_dv_measured_mps": [[round(float(x), 6) for x in row] for row in v_iso_meas.tolist()],
            "per_env_dw_measured_radps": [[round(float(x), 6) for x in row] for row in w_iso_meas.tolist()],
        }

        all_passed = all(c["passed"] for c in checks.values())
        report = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "stage": "M2-A_rigid_body_wrench_probe",
            "device": str(torch_dev),
            "sim_dt_s": sim_dt,
            "gravity_mps2": [0.0, 0.0, GRAVITY_Z],
            "box_size_m": list(BOX_SIZE_M),
            "mass_configured_kg": BOX_MASS_KG,
            "mass_physx_kg": round(meas_mass, 6),
            "inertia_analytic_diag_kgm2": [round(float(x), 8) for x in analytic_I.tolist()],
            "inertia_physx_diag_kgm2": [round(float(x), 8) for x in meas_I_diag.tolist()],
            "checks": checks,
            "passed": all_passed,
        }

        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / "probe_a_rigid.json"
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[M2-A] Saved report -> {out_json}", flush=True)
        for k, v in checks.items():
            print(f"[M2-A]   {k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
        print(f"[M2-A] Overall: {'PASS' if all_passed else 'FAIL'}", flush=True)
        return report
    finally:
        safe_close_sim_and_app(sim, simulation_app)
