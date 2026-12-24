"""M2-B: Real G1 USD groundless Isaac Lab coupling probe & dt/viscous diagnostics.

Runs interface verification and each physics-dt diagnostic in ISOLATED subprocesses
with clean `SimulationContext` teardown (`safe_close_sim_and_app`), verifying actual
`sim.get_physics_dt()`, refreshing kinematics after pose writes, and saving per-substep
time series for independent impulse verification.

Launched via:
    bash lets_go.sh -- bash script/probe_g1_mud.sh --stage b --output-dir <new_dir>
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .batched_foot import quat_wxyz_to_rotmat
from .isaac_adapter import FOOT_BODY_NAMES, IsaacG1MudAdapter
from .params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL
from .probe_rigid import safe_close_sim_and_app, validate_dt
from .wrench_utils import validate_fresh_output_dir

CONTROL_DT_S = 0.020
DIAG_DURATION_S = 0.40
TOUCH_CLEARANCE_M = 1e-6


def compute_sole_patch_min_z_rel(
    foot_link_pos_rel: torch.Tensor,
    foot_link_quat_wxyz: torch.Tensor,
    sole: G1SoleGeometry = G1SoleGeometry(),
    nx: int = 4,
    ny: int = 2,
) -> Tuple[float, float, float]:
    """Compute exact min z_rel across all nx*ny sole patches of left & right feet using M1 geometry.

    Args:
        foot_link_pos_rel: (2, 3) left/right ankle link pos relative to env_origin [m]
        foot_link_quat_wxyz: (2, 4) left/right ankle link wxyz quaternion
    Returns:
        (min_left_z_rel, min_right_z_rel, min_both_z_rel)
    """
    dtype = foot_link_pos_rel.dtype
    device = foot_link_pos_rel.device
    xs = torch.linspace(sole.x_min, sole.x_max, nx + 1, dtype=dtype, device=device)
    ys = torch.linspace(-sole.y_half, sole.y_half, ny + 1, dtype=dtype, device=device)
    xc = 0.5 * (xs[:-1] + xs[1:])
    yc = 0.5 * (ys[:-1] + ys[1:])
    XX, YY = torch.meshgrid(xc, yc, indexing="ij")
    ZZ = torch.full((nx * ny,), float(sole.z_sole), dtype=dtype, device=device)
    pts_local = torch.stack((XX.reshape(-1), YY.reshape(-1), ZZ), dim=-1)  # (P, 3)

    R = quat_wxyz_to_rotmat(foot_link_quat_wxyz)  # (2, 3, 3)
    r_rel = foot_link_pos_rel.unsqueeze(-2) + torch.einsum("fij,pj->fpi", R, pts_local)  # (2, P, 3)
    min_left = float(r_rel[0, :, 2].min().item())
    min_right = float(r_rel[1, :, 2].min().item())
    return min_left, min_right, min(min_left, min_right)


def _compute_whole_body_vertical_momentum(robot: Any, env_idx: int = 0) -> Tuple[float, float]:
    """Return (total_mass_kg, Pz_kg_mps) using real PhysX body masses and body_com_lin_vel_w."""
    masses = robot.root_physx_view.get_masses().to(device=robot.device, dtype=torch.float64)[env_idx]
    vz = robot.data.body_com_lin_vel_w[env_idx, :, 2].to(dtype=torch.float64)
    total_mass = float(masses.sum().item())
    pz = float((masses * vz).sum().item())
    return total_mass, pz


def _resolve_g1_usd(explicit_usd: Optional[Path] = None) -> Path:
    usd_str = str(explicit_usd) if explicit_usd is not None else os.environ.get("MOTION_RL_G1_USD", "")
    if not usd_str:
        raise FileNotFoundError(
            "G1 USD path not provided. Set MOTION_RL_G1_USD (e.g. via lets_go.sh) or pass --usd-path."
        )
    p = Path(usd_str).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"G1 USD file not found: {p}")
    return p


def _reset_g1(
    sim: Any,
    robot: Any,
    origins: torch.Tensor,
    root_z: float,
    sim_dt: float,
    adapter: Optional[IsaacG1MudAdapter] = None,
) -> Dict[str, float]:
    """Reset G1 to standing default joints at `origins + (0, 0, root_z)` and refresh kinematics."""
    device = origins.device

    robot.reset()
    robot._external_force_b.zero_()
    robot._external_torque_b.zero_()
    robot.has_external_wrench = False

    root_state = robot.data.default_root_state.clone()
    root_state[:, :3] = origins
    root_state[:, 2] += float(root_z)
    root_state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    root_state[:, 7:] = 0.0

    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = torch.zeros_like(robot.data.default_joint_vel)

    robot.write_root_pose_to_sim(root_state[:, :7])
    robot.write_root_velocity_to_sim(root_state[:, 7:])
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.set_joint_position_target(joint_pos)
    robot.write_data_to_sim()

    # Refresh PhysX kinematics without advancing time if forward() is available
    if hasattr(sim, "forward"):
        sim.forward()
    robot.update(sim_dt)
    if adapter is not None:
        adapter.reset()

    sole = G1SoleGeometry()
    lid = robot.body_names.index(FOOT_BODY_NAMES[0])
    rid = robot.body_names.index(FOOT_BODY_NAMES[1])
    pid = robot.body_names.index("pelvis")
    fids = [lid, rid]
    foot_pos_rel = robot.data.body_link_pos_w[0, fids] - origins[0:1]
    foot_quat = robot.data.body_link_quat_w[0, fids]
    lz, rz, min_both_z = compute_sole_patch_min_z_rel(foot_pos_rel, foot_quat, sole=sole)
    pz = float((robot.data.body_link_pos_w[0, pid, 2] - origins[0, 2]).item())
    return {
        "init_left_min_patch_z_rel_m": round(lz, 6),
        "init_right_min_patch_z_rel_m": round(rz, 6),
        "init_min_patch_z_rel_m": round(min_both_z, 6),
        "init_left_max_depth_m": round(max(0.0, -lz), 6),
        "init_right_max_depth_m": round(max(0.0, -rz), 6),
        "init_max_depth_m": round(max(0.0, -min_both_z), 6),
        "init_pelvis_z_rel_m": round(pz, 6),
    }


def _build_g1_scene(usd_path: Path, num_envs: int, dt: float, device: str) -> Tuple[Any, Any, torch.Tensor, float]:
    import isaacsim.core.utils.prims as prim_utils
    from isaaclab.assets import Articulation
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab_assets import G1_MINIMAL_CFG

    req_dt = validate_dt(dt)
    sim_cfg = SimulationCfg(dt=req_dt, device=device, gravity=(0.0, 0.0, -9.81))
    sim = SimulationContext(sim_cfg)
    sim._disable_app_control_on_stop_handle = True

    origins_list = [[float(i * 3.0), 0.0, float(i * 0.25)] for i in range(num_envs)]
    for i, orig in enumerate(origins_list):
        prim_utils.create_prim(f"/World/Origin{i}", "Xform", translation=orig)

    g1_cfg = G1_MINIMAL_CFG.replace(prim_path="/World/Origin.*/Robot")
    g1_cfg.spawn.usd_path = str(usd_path)
    g1_cfg.spawn.activate_contact_sensors = False
    robot = Articulation(cfg=g1_cfg)
    sim.reset()

    actual_dt = float(sim.get_physics_dt())
    if abs(actual_dt - req_dt) > 1e-7:
        raise RuntimeError(f"Actual sim.get_physics_dt()={actual_dt} != requested dt={req_dt}")
    origins = torch.tensor(origins_list, dtype=torch.float32, device=robot.device)
    return sim, robot, origins, actual_dt


def _compute_oscillation_metrics(series: np.ndarray) -> Dict[str, Any]:
    if len(series) < 3 or not np.all(np.isfinite(series)):
        return {"sign_flips": None, "diff_rms": None}
    diffs = np.diff(series)
    nonzero = diffs[np.abs(diffs) > 1e-6]
    flips = int(np.sum(np.sign(nonzero[1:]) != np.sign(nonzero[:-1]))) if len(nonzero) >= 2 else 0
    return {"sign_flips": flips, "diff_rms": round(float(np.sqrt(np.mean(diffs ** 2))), 4)}


def run_probe_b_interface_subtask(
    out_json: Path,
    device: str = "cuda:0",
    headless: bool = True,
    usd_path: Optional[Path] = None,
    water_content: int = 25,
) -> Dict[str, Any]:
    """Isolated Isaac Sim process for M2-B interface correctness checks."""
    resolved_usd = _resolve_g1_usd(usd_path)
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=headless, device=device)
    simulation_app = app_launcher.app
    sim: Any = None
    try:
        sim, robot, origins, actual_dt = _build_g1_scene(resolved_usd, num_envs=2, dt=0.005, device=device)
        sole = G1SoleGeometry()
        mud_cfg = BatchedMudFootConfig(
            params=TABLE_S1_VERTICAL[water_content],
            use_viscous_implicit_06kg=True,
            tangential_control_enabled=True,
        )

        # Calibrate standing root_z using exact 4x2 rotated patch lowest point + explicit clearance
        cal = _reset_g1(sim, robot, origins, root_z=0.74, sim_dt=actual_dt)
        root_z_touch = 0.74 - cal["init_min_patch_z_rel_m"] + TOUCH_CLEARANCE_M
        root_z_submerged_15mm = (0.74 - cal["init_min_patch_z_rel_m"]) - 0.015
        left_id = robot.body_names.index(FOOT_BODY_NAMES[0])

        interface_checks: Dict[str, Any] = {}

        # Check 1: Mud OFF vs Mud ON first-step response (submerged ~15 mm) + whole-body vertical momentum check
        adapter_off = IsaacG1MudAdapter(robot, mud_cfg, env_origins=origins, enabled=False)
        init_off = _reset_g1(sim, robot, origins, root_z=root_z_submerged_15mm, sim_dt=actual_dt, adapter=adapter_off)
        rec_off = adapter_off.step_and_apply(actual_dt)
        robot.write_data_to_sim()
        sim.step(render=False)
        adapter_off.notify_sim_stepped()
        robot.update(actual_dt)
        vz_off = float(robot.data.body_com_lin_vel_w[0, left_id, 2].item())
        total_mass_kg, Pz_off = _compute_whole_body_vertical_momentum(robot, env_idx=0)
        fz_off_applied = float(rec_off.mud_force_b.abs().max().item())

        for _ in range(19):
            adapter_off.step_and_apply(actual_dt)
            robot.write_data_to_sim()
            sim.step(render=False)
            adapter_off.notify_sim_stepped()
            robot.update(actual_dt)
        sole_z_after_20_off = float((robot.data.body_link_pos_w[0, left_id, 2] - origins[0, 2]).item()) + sole.z_sole

        adapter_on = IsaacG1MudAdapter(robot, mud_cfg, env_origins=origins, enabled=True)
        init_on = _reset_g1(sim, robot, origins, root_z=root_z_submerged_15mm, sim_dt=actual_dt, adapter=adapter_on)
        rec_on = adapter_on.step_and_apply(actual_dt)
        robot.write_data_to_sim()
        sim.step(render=False)
        adapter_on.notify_sim_stepped()
        robot.update(actual_dt)
        vz_on = float(robot.data.body_com_lin_vel_w[0, left_id, 2].item())
        _, Pz_on = _compute_whole_body_vertical_momentum(robot, env_idx=0)
        F_on_L = float(rec_on.wrench_out.F_mud_z[0, 0].item())
        F_on_R = float(rec_on.wrench_out.F_mud_z[0, 1].item())
        F_tot_z_applied = float(rec_on.wrench_out.F_total_w[0, :, 2].sum().item())
        dPz_meas = Pz_on - Pz_off
        dPz_expected = F_tot_z_applied * actual_dt
        dPz_abs_err = abs(dPz_meas - dPz_expected)
        dPz_rel_err = dPz_abs_err / max(abs(dPz_expected), 1e-9)

        finite_on = bool(
            torch.isfinite(rec_on.wrench_out.F_total_w).all().item()
            and torch.isfinite(rec_on.wrench_out.tau_total_w).all().item()
            and torch.isfinite(robot.data.body_com_lin_vel_w).all().item()
        )
        passed_c1 = (
            finite_on
            and (fz_off_applied == 0.0)
            and (sole_z_after_20_off < -0.04)
            and (F_on_L > 50.0)
            and (F_on_R > 50.0)
            and (vz_on > vz_off)
            and (dPz_rel_err < 0.05)  # rules out missing (0x) or double (2x) force application
        )
        interface_checks["mud_off_vs_mud_on_first_step"] = {
            "passed": passed_c1,
            "actual_physics_dt_s": actual_dt,
            "touch_clearance_m": TOUCH_CLEARANCE_M,
            "root_z_touch_m": round(root_z_touch, 6),
            "root_z_submerged_15mm_m": round(root_z_submerged_15mm, 6),
            "init_state_off": init_off,
            "init_state_on": init_on,
            "mud_off_step1_foot_vz_mps": round(vz_off, 6),
            "mud_off_step20_sole_z_rel_m": round(sole_z_after_20_off, 6),
            "mud_on_step1_foot_vz_mps": round(vz_on, 6),
            "mud_on_step1_F_mud_z_L_N": round(F_on_L, 4),
            "mud_on_step1_F_mud_z_R_N": round(F_on_R, 4),
            "whole_body_mass_kg": round(total_mass_kg, 6),
            "whole_body_Pz_off_Ns": round(Pz_off, 6),
            "whole_body_Pz_on_Ns": round(Pz_on, 6),
            "whole_body_dPz_measured_Ns": round(dPz_meas, 6),
            "whole_body_dPz_expected_Fdt_Ns": round(dPz_expected, 6),
            "whole_body_dPz_abs_err_Ns": round(dPz_abs_err, 6),
            "whole_body_dPz_rel_err": round(dPz_rel_err, 6),
            "finite": finite_on,
        }

        # Check 2: External disturbance merge, duplicate guard, baseline restore
        _reset_g1(sim, robot, origins, root_z=root_z_submerged_15mm, sim_dt=actual_dt, adapter=adapter_on)
        pelvis_id = robot.body_names.index("pelvis")
        ext_pelvis_f = torch.tensor([[[15.0, -5.0, 0.0]], [[15.0, -5.0, 0.0]]], dtype=torch.float32, device=robot.device)
        ext_pelvis_t = torch.zeros_like(ext_pelvis_f)
        robot.set_external_force_and_torque(ext_pelvis_f, ext_pelvis_t, body_ids=[pelvis_id], is_global=False)

        adapter_on.step_and_apply(actual_dt)
        duplicate_blocked = False
        try:
            adapter_on.step_and_apply(actual_dt)
        except RuntimeError:
            duplicate_blocked = True

        pelvis_preserved_apply = bool(torch.allclose(robot._external_force_b[:, pelvis_id], ext_pelvis_f[:, 0], atol=1e-6))
        adapter_on.notify_sim_stepped()
        pelvis_preserved_clear = bool(torch.allclose(robot._external_force_b[:, pelvis_id], ext_pelvis_f[:, 0], atol=1e-6))
        feet_zero_after_clear = float(robot._external_force_b[:, adapter_on._foot_ids_t].abs().max().item()) == 0.0
        has_wrench_still_true = bool(robot.has_external_wrench)

        passed_c2 = (
            duplicate_blocked
            and pelvis_preserved_apply
            and pelvis_preserved_clear
            and feet_zero_after_clear
            and has_wrench_still_true
        )
        interface_checks["disturbance_merge_and_no_duplicate"] = {
            "passed": passed_c2,
            "duplicate_substep_blocked": duplicate_blocked,
            "pelvis_disturbance_preserved_after_apply": pelvis_preserved_apply,
            "pelvis_disturbance_preserved_after_clear": pelvis_preserved_clear,
            "feet_wrench_zero_after_clear": feet_zero_after_clear,
            "has_external_wrench_kept_true_for_pelvis": has_wrench_still_true,
        }

        # Check 3: Partial reset isolation (including robot.reset before adapter.reset -> zero ghost force)
        _reset_g1(sim, robot, origins, root_z=root_z_submerged_15mm, sim_dt=actual_dt, adapter=adapter_on)
        for _ in range(5):
            adapter_on.step_and_apply(actual_dt)
            robot.write_data_to_sim()
            sim.step(render=False)
            adapter_on.notify_sim_stepped()
            robot.update(actual_dt)
        q_env0_before = adapter_on.model.channels.q[0].clone()
        robot.reset(env_ids=[1])
        adapter_on.reset(env_ids=[1])
        env0_intact = bool(torch.equal(adapter_on.model.channels.q[0], q_env0_before))
        env1_cleared = bool(
            (not adapter_on.model.channels.in_contact[1].any().item())
            and float(adapter_on.model.channels.q[1].abs().max().item()) == 0.0
            and float(robot._external_force_b[1].abs().max().item()) == 0.0
        )
        passed_c3 = env0_intact and env1_cleared
        interface_checks["partial_reset_isolation"] = {
            "passed": passed_c3,
            "env0_untouched": env0_intact,
            "env1_cleared_no_ghost_force": env1_cleared,
        }

        payload = {
            "usd_path": str(resolved_usd),
            "root_z_touch_m": root_z_touch,
            "interface_checks": interface_checks,
            "interface_passed": all(c["passed"] for c in interface_checks.values()),
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return payload
    finally:
        safe_close_sim_and_app(sim, simulation_app)


def run_probe_b_diag_subtask(
    out_json: Path,
    dt_val: float,
    root_z_touch: float,
    device: str = "cuda:0",
    headless: bool = True,
    usd_path: Optional[Path] = None,
    water_content: int = 25,
) -> Dict[str, Any]:
    """Isolated Isaac Sim process for one physics dt across raw_d4a and implicit_06kg."""
    resolved_usd = _resolve_g1_usd(usd_path)
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=headless, device=device)
    simulation_app = app_launcher.app
    sim: Any = None
    try:
        sim, robot, origins, actual_dt = _build_g1_scene(resolved_usd, num_envs=1, dt=dt_val, device=device)
        pelvis_id = robot.body_names.index("pelvis")
        decimation = int(round(CONTROL_DT_S / actual_dt))
        n_ctrl_steps = int(round(DIAG_DURATION_S / CONTROL_DT_S))

        runs: Dict[str, Any] = {}
        for mode_name, use_06kg in (("raw_d4a", False), ("implicit_06kg", True)):
            tag = f"{mode_name}_dt{actual_dt * 1000.0:g}ms"
            cfg_d = BatchedMudFootConfig(
                params=TABLE_S1_VERTICAL[water_content],
                use_viscous_implicit_06kg=use_06kg,
                tangential_control_enabled=True,
            )
            ad_d = IsaacG1MudAdapter(robot, cfg_d, env_origins=origins, enabled=True)
            init_state = _reset_g1(sim, robot, origins, root_z=root_z_touch, sim_dt=actual_dt, adapter=ad_d)

            time_hist: List[float] = []
            fz_tot_hist: List[float] = []
            sink_hist: List[float] = []
            pelvis_z_hist: List[float] = []
            all_finite = True
            first_nonfinite_step: Optional[int] = None
            total_substeps = 0

            for _ in range(n_ctrl_steps):
                robot.set_joint_position_target(robot.data.default_joint_pos)
                for _ in range(decimation):
                    rec = ad_d.step_and_apply(actual_dt)
                    robot.write_data_to_sim()
                    sim.step(render=False)
                    ad_d.notify_sim_stepped()
                    robot.update(actual_dt)
                    total_substeps += 1

                    fz_sum = float(rec.wrench_out.F_mud_z[0].sum().item())
                    max_sink = float(rec.wrench_out.max_depth_m[0].max().item())
                    pz = float((robot.data.body_link_pos_w[0, pelvis_id, 2] - origins[0, 2]).item())
                    step_finite = bool(
                        np.isfinite(fz_sum)
                        and np.isfinite(max_sink)
                        and np.isfinite(pz)
                        and torch.isfinite(robot.data.root_pos_w).all().item()
                        and torch.isfinite(robot.data.root_lin_vel_w).all().item()
                    )
                    if not step_finite and all_finite:
                        all_finite = False
                        first_nonfinite_step = total_substeps
                    time_hist.append(round(total_substeps * actual_dt, 6))
                    fz_tot_hist.append(fz_sum)
                    sink_hist.append(max_sink)
                    pelvis_z_hist.append(pz)

            fz_arr = np.asarray(fz_tot_hist, dtype=np.float64)
            sink_arr = np.asarray(sink_hist, dtype=np.float64)
            pz_arr = np.asarray(pelvis_z_hist, dtype=np.float64)
            osc = _compute_oscillation_metrics(fz_arr)

            # Save per-substep series to npz for independent impulse verification
            npz_path = out_json.parent / f"diag_{tag}.npz"
            np.savez_compressed(
                npz_path,
                time_s=np.asarray(time_hist, dtype=np.float64),
                dt_s=np.asarray(actual_dt, dtype=np.float64),
                F_mud_z_total_N=fz_arr,
                max_sinkage_m=sink_arr,
                pelvis_z_rel_m=pz_arr,
            )

            runs[tag] = {
                "viscous_mode": mode_name,
                "use_viscous_implicit_06kg": use_06kg,
                "requested_dt_s": float(dt_val),
                "actual_physics_dt_s": actual_dt,
                "control_dt_s": CONTROL_DT_S,
                "decimation": decimation,
                "total_substeps": total_substeps,
                "init_state": init_state,
                "series_npz": str(npz_path),
                "finite": all_finite,
                "first_nonfinite_step": first_nonfinite_step,
                "peak_F_mud_z_total_N": round(float(np.nanmax(fz_arr)), 4) if all_finite else None,
                "min_F_mud_z_total_N": round(float(np.nanmin(fz_arr)), 4) if all_finite else None,
                "impulse_F_mud_z_total_Ns": round(float(np.sum(fz_arr) * actual_dt), 6) if all_finite else None,
                "max_sinkage_m": round(float(np.nanmax(sink_arr)), 6) if all_finite else None,
                "final_pelvis_z_rel_m": round(float(pz_arr[-1]), 6) if all_finite else None,
                "oscillation": osc,
            }

        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"runs": runs}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"runs": runs}
    finally:
        safe_close_sim_and_app(sim, simulation_app)


def run_probe_b(
    output_dir: Path,
    device: str = "cuda:0",
    headless: bool = True,
    usd_path: Optional[Path] = None,
    water_content: int = 25,
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    """Orchestrate isolated Isaac Sim subprocesses for M2-B interface checks and 3 dt diagnostics."""
    out_dir = validate_fresh_output_dir(output_dir, allow_overwrite=allow_overwrite)
    resolved_usd = _resolve_g1_usd(usd_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_dir = out_dir / "subtasks"
    sub_dir.mkdir(parents=True, exist_ok=True)

    def _run_sub(extra_args: List[str], expected_json: Path, required_keys: Sequence[str] = ()) -> Dict[str, Any]:
        if expected_json.exists():
            expected_json.unlink()
        cmd = [
            sys.executable, "-u", "-m", "mud_GPU_env.probe_cli",
            "--stage", "b",
            "--output-dir", str(out_dir),
            "--device", device,
            "--usd-path", str(resolved_usd),
            "--water-content", str(water_content),
            "--allow-overwrite",
            *extra_args,
        ]
        if not headless:
            cmd.append("--gui")
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"M2-B subtask failed (rc={proc.returncode}): {' '.join(cmd)}")
        if not expected_json.is_file():
            raise RuntimeError(f"M2-B subtask exited 0 but did not write expected JSON: {expected_json}")
        payload = json.loads(expected_json.read_text(encoding="utf-8"))
        for k in required_keys:
            if k not in payload:
                raise RuntimeError(f"M2-B subtask JSON {expected_json} missing key {k!r}")
        return payload

    iface_json = sub_dir / "b_interface.json"
    iface_data = _run_sub(
        ["--b-subtask", "interface", "--subtask-out", str(iface_json)],
        expected_json=iface_json,
        required_keys=("root_z_touch_m", "interface_checks", "interface_passed"),
    )
    root_z_touch = float(iface_data["root_z_touch_m"])

    diag_runs: Dict[str, Any] = {}
    for dt_val in (0.005, 0.0025, 0.00125):
        diag_json = sub_dir / f"b_diag_dt{dt_val * 1000.0:g}ms.json"
        diag_payload = _run_sub(
            [
                "--b-subtask", "diag",
                "--dt", f"{dt_val:g}",
                "--root-z-touch", f"{root_z_touch:.8f}",
                "--subtask-out", str(diag_json),
            ],
            expected_json=diag_json,
            required_keys=("runs",),
        )
        diag_runs.update(diag_payload["runs"])

    sensitivity: Dict[str, Any] = {}
    for mode_name in ("raw_d4a", "implicit_06kg"):
        base = diag_runs[f"{mode_name}_dt5ms"]
        sens_m: Dict[str, Any] = {}
        for dt_tag in ("dt2.5ms", "dt1.25ms"):
            cur = diag_runs[f"{mode_name}_{dt_tag}"]
            if base["finite"] and cur["finite"]:
                sens_m[dt_tag] = {
                    "peak_Fz_diff_N": round(cur["peak_F_mud_z_total_N"] - base["peak_F_mud_z_total_N"], 4),
                    "impulse_diff_Ns": round(cur["impulse_F_mud_z_total_Ns"] - base["impulse_F_mud_z_total_Ns"], 6),
                    "max_sinkage_diff_m": round(cur["max_sinkage_m"] - base["max_sinkage_m"], 6),
                }
            else:
                sens_m[dt_tag] = {"note": "non-finite encountered; raw status preserved without clipping"}
        sensitivity[mode_name] = sens_m

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "M2-B_g1_adapter_and_diagnostics",
        "usd_path": str(resolved_usd),
        "water_content_pct": water_content,
        "isolated_subprocesses": True,
        "interface_checks": iface_data["interface_checks"],
        "interface_passed": bool(iface_data["interface_passed"]),
        "physics_diagnostics": {
            "engineering_note": (
                "0.6 kg equivalent damping approximation is an engineering approximation from CPU E4 "
                "and cannot be assumed as production config without closed-loop M2/M3 validation. "
                "Diagnostics are reported independently of interface_passed without clipping."
            ),
            "runs": diag_runs,
            "dt_sensitivity_vs_5ms": sensitivity,
        },
        "passed": bool(iface_data["interface_passed"]),
    }

    out_json = out_dir / "probe_b_g1_adapter.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[M2-B] Saved report -> {out_json}", flush=True)
    for k, v in report["interface_checks"].items():
        print(f"[M2-B]   interface/{k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
    print(f"[M2-B] Interface Overall: {'PASS' if report['interface_passed'] else 'FAIL'}", flush=True)
    return report
