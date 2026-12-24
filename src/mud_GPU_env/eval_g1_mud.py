"""M3 Stage 2: Paired rigid-ground vs groundless-mud fixed-policy closed-loop evaluator for G1.

Features:
  - Non-Isaac parent process spawns isolated Isaac Sim workers for `--mode rigid` and `--mode mud`
    (or `--mode paired` running both sequentially in separate clean processes), removes stale
    target JSON before launch, and verifies fresh JSON + returncode (immune to Kit close rc=0).
  - Reuses `script/g1_baseline.py` (`configure_forward_replay`, `make_env`), `script/gain_run.py`
    (`restore_configs`), `go2_gain.learning.GainRunner`, and M2 `IsaacG1MudAdapter` /
    `MudContactTimeTracker` / `NonFootFallDetector` without modifying any old files.
  - Parameterized physics dt (default 0.0003125 s, 20 ms control period fixed), W25 raw_d4a default.
  - Removes rigid ground plane (`cfg.scene.terrain = None`, plus fallback check on `/World/ground`)
    in mud mode while keeping robot self-collision and `contact_forces` intact via
    `MudContactSensorProxy` and positive-support `feet_slide` reward replacement.
  - Logs `orig_sensor_foot_force_w` in substeps to verify zero hidden rigid support.
  - Records full substep & control-step trajectories (including initial root/joint state, obs_policy,
    obs_history, action, command) and post-fall tail strictly BEFORE any auto-reset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .closed_loop_core import (
    M3_CONTACT_MAPPING_SPEC,
    MudContactSensorProxy,
    compare_rigid_and_mud_runs,
    compute_episode_metrics,
    compute_foot_center_sinkage,
    compute_mud_feet_slide_penalty,
    partition_m3_fall_body_indices,
)
from .contact_diagnostics import MudContactTimeTracker, NonFootFallDetector
from .isaac_adapter import FOOT_BODY_NAMES, IsaacG1MudAdapter
from .params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL
from .probe_cli import verify_fresh_stage_report
from .probe_rigid import safe_close_sim_and_app, validate_dt
from .wrench_utils import validate_fresh_output_dir

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTROL_DT_S = 0.020


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _disable_ground_plane_colliders(ground_root_prefix: str = "/World/ground") -> int:
    """Fallback: disable UsdPhysics.CollisionAPI on any prim under `/World/ground`."""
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


def _extract_obs_np(obs: Any, key: str) -> Optional[np.ndarray]:
    if isinstance(obs, dict) or hasattr(obs, "get"):
        if key not in obs:
            return None
        val = obs[key]
    else:
        if key != "policy":
            return None
        val = obs
    return val.detach().cpu().numpy().astype(np.float32, copy=True)


def _run_closed_loop_worker(args: argparse.Namespace, ground_mode: str) -> Dict[str, Any]:
    """Isolated Isaac Sim worker executing one rigid or mud closed-loop policy rollout."""
    import torch
    from isaaclab.app import AppLauncher

    for p in (REPO_ROOT / "src", REPO_ROOT / "script"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)

    req_dt = validate_dt(args.physics_dt)
    decimation = int(round(CONTROL_DT_S / req_dt))
    if decimation < 1 or abs(decimation * req_dt - CONTROL_DT_S) > 1e-7:
        raise ValueError(f"physics_dt={req_dt} does not evenly divide control_dt={CONTROL_DT_S}")

    ckpt_path = args.checkpoint.expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    app_launcher = AppLauncher(headless=args.headless, device=args.device)
    simulation_app = app_launcher.app
    env: Any = None
    sim_ref: Any = None

    try:
        import isaaclab_tasks  # noqa: F401 - register G1 tasks
        from g1_baseline import configure_forward_replay, make_env
        from gain_run import restore_configs
        from go2_gain.learning import GainRunner

        cfg, agent = restore_configs(ckpt_path)
        configure_forward_replay(cfg, float(args.speed), float(args.duration))
        cfg.sim.dt = req_dt
        cfg.decimation = decimation
        cfg.sim.render_interval = decimation
        if hasattr(cfg.scene, "contact_forces"):
            cfg.scene.contact_forces.update_period = 0.0

        terrain_removed = False
        if ground_mode == "mud":
            # Prefer removing rigid terrain plane completely before scene creation
            if hasattr(cfg.scene, "terrain"):
                cfg.scene.terrain = None
                terrain_removed = True
            if hasattr(cfg, "curriculum") and hasattr(cfg.curriculum, "terrain_levels"):
                cfg.curriculum.terrain_levels = None

            # Replace feet_slide reward function (if present) to use positive_support tracker
            # instead of legacy ContactSensor.net_forces_w_history (preserving raw sensor).
            if hasattr(cfg, "rewards") and getattr(cfg.rewards, "feet_slide", None) is not None:
                def _mud_feet_slide(env_inner: Any) -> torch.Tensor:
                    tr = getattr(env_inner, "_m3_mud_tracker", None)
                    fids = getattr(env_inner, "_m3_foot_body_ids", None)
                    if tr is None or fids is None:
                        return torch.zeros(env_inner.num_envs, device=env_inner.device)
                    vel = env_inner.scene["robot"].data.body_com_lin_vel_w[:, fids]
                    return compute_mud_feet_slide_penalty(vel, tr.in_contact)

                cfg.rewards.feet_slide.func = _mud_feet_slide
                cfg.rewards.feet_slide.params = {}

        env = make_env(args, cfg, agent)
        unwrapped = env.unwrapped
        sim_ref = unwrapped.sim
        sim_ref._disable_app_control_on_stop_handle = True

        # Verify actual PhysX dt directly from sim.get_physics_dt()
        actual_dt = float(unwrapped.sim.get_physics_dt())
        if abs(actual_dt - req_dt) > 1e-7:
            raise RuntimeError(f"Actual sim.get_physics_dt()={actual_dt} != requested {req_dt}")

        disabled_ground = 0
        if ground_mode == "mud":
            disabled_ground = _disable_ground_plane_colliders("/World/ground")
            if (not terrain_removed) and (disabled_ground < 1):
                raise RuntimeError("Failed to remove or disable ground collider in mud mode")

        scene = unwrapped.scene
        robot = scene["robot"]
        orig_sensor = scene.sensors["contact_forces"]
        sole = G1SoleGeometry()

        foot_body_ids = [robot.body_names.index(n) for n in FOOT_BODY_NAMES]
        foot_sensor_ids = [orig_sensor.body_names.index(n) for n in FOOT_BODY_NAMES]
        pelvis_id = robot.body_names.index("pelvis")
        torso_id = robot.body_names.index("torso_link")
        if ground_mode == "mud":
            body_part = partition_m3_fall_body_indices(
                robot.body_names,
                include_ankle_pitch_in_nonfoot_fall=bool(args.include_ankle_pitch_in_nonfoot_fall),
            )
            non_foot_body_ids = body_part["non_foot_body_ids"]
            ankle_pitch_body_ids = body_part["ankle_pitch_body_ids"]
            non_foot_body_ids_t = torch.tensor(non_foot_body_ids, dtype=torch.long, device=robot.device)
        else:
            body_part = None
            non_foot_body_ids = [i for i in range(len(robot.body_names)) if i not in foot_body_ids]
            ankle_pitch_body_ids = []
            non_foot_body_ids_t = None
        env_origins = scene.env_origins.to(device=robot.device, dtype=torch.float32)

        mud_dtype = torch.float64 if args.mud_dtype == "float64" else torch.float32
        adapter: Optional[IsaacG1MudAdapter] = None
        tracker: Optional[MudContactTimeTracker] = None
        fall_detector = NonFootFallDetector()

        if ground_mode == "mud":
            mud_cfg = BatchedMudFootConfig(
                params=TABLE_S1_VERTICAL[int(args.water_content)],
                use_viscous_implicit_06kg=(args.viscous_mode == "implicit_06kg"),
                tangential_control_enabled=True,
            )
            adapter = IsaacG1MudAdapter(
                robot, mud_cfg, env_origins=env_origins, sole=sole, enabled=True, dtype=mud_dtype
            )
            tracker = MudContactTimeTracker(
                num_envs=env.num_envs, device=robot.device, dtype=torch.float32
            )
            unwrapped._m3_mud_tracker = tracker
            unwrapped._m3_foot_body_ids = foot_body_ids
            scene.sensors["contact_forces"] = MudContactSensorProxy(orig_sensor, tracker, foot_sensor_ids)

        orig_write = scene.write_data_to_sim
        orig_sim_step = unwrapped.sim.step
        orig_update = scene.update
        orig_reset_idx = unwrapped._reset_idx

        E = int(env.num_envs)
        first_ep_active = np.ones((E,), dtype=bool)
        first_ep_ended = np.zeros((E,), dtype=bool)
        fall_recorded = np.zeros((E,), dtype=bool)
        auto_reset_occurred = np.zeros((E,), dtype=bool)
        fall_times_s: List[float] = []
        fall_reasons: List[str] = []
        fall_trigger_details: List[Dict[str, Any]] = []
        tail_remaining = np.zeros((E,), dtype=np.int64)
        post_fall_tail_steps = max(0, int(round(float(args.post_fall_tail_s) / actual_dt)))

        state: Dict[str, Any] = {
            "recording": False,
            "control_step": -1,
            "substep_in_ctrl": 0,
            "sim_time_s": 0.0,
            "last_adapter_rec": None,
            "non_foot_fallen_step": np.zeros((E,), dtype=bool),
            "non_foot_reason_step": ["" for _ in range(E)],
            "non_foot_trigger_detail": [None for _ in range(E)],
        }
        substep_records: List[Dict[str, np.ndarray]] = []
        control_records: List[Dict[str, np.ndarray]] = []

        def hooked_write() -> None:
            if state["recording"] and adapter is not None and state["substep_in_ctrl"] < decimation:
                state["last_adapter_rec"] = adapter.step_and_apply(actual_dt)
            orig_write()

        def hooked_sim_step(*s_args: Any, **s_kwargs: Any) -> Any:
            out = orig_sim_step(*s_args, **s_kwargs)
            if adapter is not None and adapter._applied_this_substep:
                adapter.notify_sim_stepped()
            return out

        def hooked_reset_idx(env_ids: Any) -> None:
            orig_reset_idx(env_ids)
            if adapter is not None:
                adapter.reset(env_ids)
            if tracker is not None:
                tracker.reset(env_ids)
            # Mark auto-reset so post-fall tail stops cleanly and never mixes reset states
            ids_np = env_ids.detach().cpu().numpy().reshape(-1) if hasattr(env_ids, "detach") else np.asarray(env_ids).reshape(-1)
            for idx_e in ids_np:
                auto_reset_occurred[int(idx_e)] = True
                tail_remaining[int(idx_e)] = 0

        def hooked_update(dt: float) -> Any:
            out = orig_update(dt)
            if not state["recording"] or state["substep_in_ctrl"] >= decimation:
                return out

            state["sim_time_s"] += float(dt)
            sub_idx = state["substep_in_ctrl"]
            state["substep_in_ctrl"] += 1
            if state["substep_in_ctrl"] >= decimation:
                state["recording"] = False

            rdata = robot.data
            orig_sdata = orig_sensor.data
            origin_exp = env_origins.unsqueeze(1)

            f_pos_w = rdata.body_link_pos_w[:, foot_body_ids]
            f_quat = rdata.body_link_quat_w[:, foot_body_ids]
            f_linv_w = rdata.body_com_lin_vel_w[:, foot_body_ids]
            f_pos_rel = f_pos_w - origin_exp

            center_sink = compute_foot_center_sinkage(f_pos_rel, f_quat, sole=sole, mud_surface_z=0.0)
            slip_xy = torch.linalg.norm(f_linv_w[..., :2], dim=-1)
            orig_net_f_feet = orig_sdata.net_forces_w[:, foot_sensor_ids]

            pelvis_rel = rdata.body_link_pos_w[:, pelvis_id] - env_origins
            pelvis_q = rdata.body_link_quat_w[:, pelvis_id]
            torso_rel = rdata.body_link_pos_w[:, torso_id] - env_origins
            nf_pos_rel = rdata.body_link_pos_w[:, non_foot_body_ids] - origin_exp
            fdiag = fall_detector.evaluate(pelvis_rel, pelvis_q, torso_rel, nf_pos_rel)

            if ground_mode == "mud" and state["last_adapter_rec"] is not None:
                wout = state["last_adapter_rec"].wrench_out
                assert tracker is not None
                cls = tracker.update(wout, float(dt))
                f_force_w = wout.F_total_w
                f_torque_w = wout.tau_total_w
                f_mud_fz = wout.F_mud_z
                f_suc_fz = wout.F_suction_z
                f_max_sink = wout.max_depth_m
                f_neg_imp = torch.clamp_max(wout.F_mud_z, 0.0) * float(dt)
                f_subm = cls.is_submerged
                f_pos_sup = cls.is_positive_support
                f_suc_only = cls.is_suction_only
            else:
                f_force_w = orig_net_f_feet
                f_torque_w = torch.full_like(orig_net_f_feet, float("nan"))  # unmeasured on rigid ground
                f_mud_fz = orig_net_f_feet[..., 2]
                f_suc_fz = torch.zeros_like(f_mud_fz)
                f_max_sink = center_sink
                f_neg_imp = torch.zeros_like(f_mud_fz)
                f_pos_sup = orig_sdata.current_contact_time[:, foot_sensor_ids] > 0.0
                f_subm = f_pos_sup
                f_suc_only = torch.zeros_like(f_pos_sup)

            nf_fallen_np = fdiag.fallen.detach().cpu().numpy()
            mud_extra_sub: Dict[str, np.ndarray] = {}
            if ground_mode == "mud":
                nf_z_rel = nf_pos_rel[..., 2] - float(fall_detector.mud_surface_z)
                min_nf_z, min_nf_local = torch.min(nf_z_rel, dim=-1)
                assert non_foot_body_ids_t is not None
                min_nf_robot_idx = non_foot_body_ids_t[min_nf_local]
                if ankle_pitch_body_ids:
                    ap_z_rel = rdata.body_link_pos_w[:, ankle_pitch_body_ids, 2] - env_origins[:, 2:3] - float(fall_detector.mud_surface_z)
                    ap_min_z = torch.min(ap_z_rel, dim=-1).values
                else:
                    ap_min_z = torch.full((E,), float("inf"), device=robot.device, dtype=torch.float32)
                ap_warn = ap_min_z < float(fall_detector.non_foot_mud_margin_m)
                mud_extra_sub = {
                    "min_non_foot_z_m": min_nf_z.detach().cpu().numpy().astype(np.float64),
                    "min_non_foot_body_idx": min_nf_robot_idx.detach().cpu().numpy().astype(np.int32),
                    "ankle_pitch_min_z_m": ap_min_z.detach().cpu().numpy().astype(np.float64),
                    "ankle_pitch_below_mud_warn": ap_warn.detach().cpu().numpy().astype(bool),
                }
                for e in range(E):
                    if first_ep_active[e] and nf_fallen_np[e]:
                        state["non_foot_fallen_step"][e] = True
                        reasons = []
                        if bool(fdiag.pelvis_too_low[e].item()):
                            reasons.append("pelvis_too_low")
                        if bool(fdiag.torso_too_low[e].item()):
                            reasons.append("torso_too_low")
                        if bool(fdiag.bad_orientation[e].item()):
                            reasons.append("bad_orientation")
                        if bool(fdiag.non_foot_below_mud[e].item()):
                            reasons.append("non_foot_below_mud")
                        if bool(fdiag.nonfinite_state[e].item()):
                            reasons.append("nonfinite_state")
                        reason_str = "+".join(reasons) or "non_foot_fall"
                        state["non_foot_reason_step"][e] = reason_str
                        if state["non_foot_trigger_detail"][e] is None:
                            b_idx = int(min_nf_robot_idx[e].item())
                            state["non_foot_trigger_detail"][e] = {
                                "env_id": e,
                                "time_s": round(state["sim_time_s"], 7),
                                "control_step": int(state["control_step"]),
                                "substep_idx": int(sub_idx),
                                "reason": reason_str,
                                "pelvis_z_m": round(float(pelvis_rel[e, 2].item()), 6),
                                "pelvis_tilt_deg": round(math.degrees(float(fdiag.tilt_angle_rad[e].item())), 4),
                                "torso_z_m": round(float(torso_rel[e, 2].item()), 6),
                                "min_non_foot_z_m": round(float(min_nf_z[e].item()), 6),
                                "min_non_foot_body_idx": b_idx,
                                "min_non_foot_body_name": str(robot.body_names[b_idx]),
                                "ankle_pitch_min_z_m": round(float(ap_min_z[e].item()), 6),
                            }

            in_tail = (~first_ep_active) & (tail_remaining > 0) & (~auto_reset_occurred)
            if np.any(first_ep_active | in_tail):
                sub_rec = {
                    "time_s": np.asarray(state["sim_time_s"], dtype=np.float64),
                    "dt_s": np.asarray(float(dt), dtype=np.float64),
                    "control_step": np.asarray(state["control_step"], dtype=np.int32),
                    "substep_idx": np.asarray(sub_idx, dtype=np.int32),
                    "first_episode_valid": first_ep_active.copy(),
                    "first_episode_ended": first_ep_ended.copy(),
                    "post_fall_tail": in_tail.copy(),
                    "post_fall_after_auto_reset": (in_tail & auto_reset_occurred).copy(),
                    "root_pos_w": rdata.root_pos_w.detach().cpu().numpy().astype(np.float64),
                    "root_quat_wxyz": rdata.root_quat_w.detach().cpu().numpy().astype(np.float64),
                    "root_lin_vel_b": rdata.root_lin_vel_b.detach().cpu().numpy().astype(np.float64),
                    "root_lin_vel_w": rdata.root_lin_vel_w.detach().cpu().numpy().astype(np.float64),
                    "root_ang_vel_w": rdata.root_ang_vel_w.detach().cpu().numpy().astype(np.float64),
                    "foot_link_pos_w": f_pos_w.detach().cpu().numpy().astype(np.float64),
                    "foot_link_quat_wxyz": f_quat.detach().cpu().numpy().astype(np.float64),
                    "foot_com_lin_vel_w": f_linv_w.detach().cpu().numpy().astype(np.float64),
                    "foot_center_sinkage_m": center_sink.detach().cpu().numpy().astype(np.float64),
                    "foot_max_sinkage_m": f_max_sink.detach().cpu().numpy().astype(np.float64),
                    "foot_force_w": f_force_w.detach().cpu().numpy().astype(np.float64),
                    "orig_sensor_foot_force_w": orig_net_f_feet.detach().cpu().numpy().astype(np.float64),
                    "foot_torque_w": f_torque_w.detach().cpu().numpy().astype(np.float64),
                    "foot_mud_fz_N": f_mud_fz.detach().cpu().numpy().astype(np.float64),
                    "foot_suction_fz_N": f_suc_fz.detach().cpu().numpy().astype(np.float64),
                    "foot_negative_impulse_step_Ns": f_neg_imp.detach().cpu().numpy().astype(np.float64),
                    "foot_slip_speed_mps": slip_xy.detach().cpu().numpy().astype(np.float64),
                    "foot_submerged": f_subm.detach().cpu().numpy().astype(bool),
                    "foot_positive_support": f_pos_sup.detach().cpu().numpy().astype(bool),
                    "foot_suction_only": f_suc_only.detach().cpu().numpy().astype(bool),
                    "non_foot_fallen": nf_fallen_np.astype(bool),
                    "pelvis_too_low": fdiag.pelvis_too_low.detach().cpu().numpy().astype(bool),
                    "torso_too_low": fdiag.torso_too_low.detach().cpu().numpy().astype(bool),
                    "bad_orientation": fdiag.bad_orientation.detach().cpu().numpy().astype(bool),
                    "non_foot_below_mud": fdiag.non_foot_below_mud.detach().cpu().numpy().astype(bool),
                }
                if mud_extra_sub:
                    sub_rec.update(mud_extra_sub)
                substep_records.append(sub_rec)
            # In-place update avoids Python closure UnboundLocalError
            tail_remaining[:] = np.maximum(0, tail_remaining - in_tail.astype(np.int64))
            return out

        scene.write_data_to_sim = hooked_write
        unwrapped.sim.step = hooked_sim_step
        scene.update = hooked_update
        unwrapped._reset_idx = hooked_reset_idx

        runner = GainRunner(env, agent, log_dir=None, device=args.device)
        runner.load(str(ckpt_path), load_optimizer=False, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)

        obs = env.get_observations()
        init_root_pos_w = robot.data.root_pos_w.detach().cpu().numpy().astype(np.float64).copy()
        init_root_quat_wxyz = robot.data.root_quat_w.detach().cpu().numpy().astype(np.float64).copy()
        init_joint_pos = robot.data.joint_pos.detach().cpu().numpy().astype(np.float64).copy()
        init_joint_vel = robot.data.joint_vel.detach().cpu().numpy().astype(np.float64).copy()
        initial_xy = init_root_pos_w[:, :2].copy()
        max_ctrl_steps = int(round(float(args.duration) / float(unwrapped.step_dt)))
        t0_wall = time.perf_counter()

        with torch.inference_mode():
            for ctrl_idx in range(max_ctrl_steps):
                if not simulation_app.is_running():
                    raise RuntimeError("Simulator closed during M3 evaluation")
                obs_policy_np = _extract_obs_np(obs, "policy")
                assert obs_policy_np is not None
                obs_hist_np = _extract_obs_np(obs, "history")
                actions = policy(obs)
                act_np = actions.detach().cpu().numpy().astype(np.float32, copy=True)
                cmd_np = unwrapped.command_manager.get_command("base_velocity").detach().cpu().numpy().astype(np.float32, copy=True)

                in_tail_ctrl = (~first_ep_active) & (tail_remaining > 0) & (~auto_reset_occurred)
                if np.any(first_ep_active | in_tail_ctrl):
                    rec_c: Dict[str, np.ndarray] = {
                        "time_s": np.asarray((ctrl_idx + 1) * float(unwrapped.step_dt), dtype=np.float64),
                        "control_step": np.asarray(ctrl_idx, dtype=np.int32),
                        "first_episode_valid": first_ep_active.copy(),
                        "obs_policy": obs_policy_np,
                        "action": act_np,
                        "command": cmd_np,
                    }
                    if obs_hist_np is not None:
                        rec_c["obs_history"] = obs_hist_np
                    control_records.append(rec_c)

                state["control_step"] = ctrl_idx
                state["substep_in_ctrl"] = 0
                state["non_foot_fallen_step"][:] = False
                state["non_foot_reason_step"] = ["" for _ in range(E)]
                state["non_foot_trigger_detail"] = [None for _ in range(E)]
                state["recording"] = True

                obs, _, done, _ = env.step(actions)
                state["recording"] = False

                term_np = unwrapped.reset_terminated.detach().cpu().numpy().astype(bool)
                done_np = done.detach().cpu().numpy().astype(bool)

                for e in range(E):
                    if not first_ep_active[e]:
                        continue
                    fell_now = bool(term_np[e] or (ground_mode == "mud" and state["non_foot_fallen_step"][e]))
                    if fell_now:
                        first_ep_active[e] = False
                        first_ep_ended[e] = True
                        fall_recorded[e] = True
                        fall_times_s.append(round(state["sim_time_s"], 6))
                        reason = state["non_foot_reason_step"][e] if (ground_mode == "mud" and state["non_foot_fallen_step"][e]) else "env_reset_terminated"
                        fall_reasons.append(reason)
                        if ground_mode == "mud":
                            detail = dict(state["non_foot_trigger_detail"][e] or {
                                "env_id": e,
                                "time_s": round(state["sim_time_s"], 7),
                                "control_step": int(ctrl_idx),
                                "reason": reason,
                            })
                            detail["env_reset_terminated"] = bool(term_np[e])
                            detail["auto_reset_triggered"] = bool(auto_reset_occurred[e])
                            fall_trigger_details.append(detail)
                        # Only record post-fall tail if env did NOT auto-reset on this step
                        tail_remaining[e] = 0 if auto_reset_occurred[e] else post_fall_tail_steps
                    elif done_np[e]:
                        first_ep_active[e] = False
                        first_ep_ended[e] = True

                if (not np.any(first_ep_active)) and (not np.any(tail_remaining > 0)):
                    break

        wall_s = time.perf_counter() - t0_wall
        sub_arrays = {k: np.stack([r[k] for r in substep_records], axis=0) for k in substep_records[0].keys()}
        ctrl_arrays = {k: np.stack([r[k] for r in control_records], axis=0) for k in control_records[0].keys()}
        ctrl_arrays["init_root_pos_w"] = init_root_pos_w
        ctrl_arrays["init_root_quat_wxyz"] = init_root_quat_wxyz
        ctrl_arrays["init_joint_pos"] = init_joint_pos
        ctrl_arrays["init_joint_vel"] = init_joint_vel

        np.savez_compressed(out_dir / "substeps.npz", **sub_arrays)
        np.savez_compressed(out_dir / "control_steps.npz", **ctrl_arrays)

        # Rigid mode leaves foot_torque_w as NaN (unmeasured), so exclude it from finiteness check on rigid
        sub_for_metrics = dict(sub_arrays)
        if ground_mode == "rigid":
            sub_for_metrics.pop("foot_torque_w", None)

        fall_info = {
            "fallen_envs": int(fall_recorded.sum()),
            "fallen_mask": fall_recorded.tolist(),
            "fall_times_s": fall_times_s,
            "fall_reasons": fall_reasons,
        }
        metrics = compute_episode_metrics(
            sub_for_metrics,
            ctrl_arrays,
            float(args.speed),
            initial_xy,
            fall_info,
            ground_mode=ground_mode,
            expected_full_substeps=max_ctrl_steps * decimation,
            initial_quat_wxyz=init_root_quat_wxyz,
            robot_body_names=list(robot.body_names) if ground_mode == "mud" else None,
        )
        ok = bool(
            metrics.get("finite", False)
            and metrics.get("command_match_ok", False)
            and metrics.get("full_steps_ok", False)
            and ("error" not in metrics)
        )

        report = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "ground_mode": ground_mode,
            "ok": ok,
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": _file_sha256(ckpt_path),
            "speed_cmd_mps": float(args.speed),
            "duration_s": float(args.duration),
            "num_envs": E,
            "seed": int(args.seed),
            "device": str(args.device),
            "requested_physics_dt_s": req_dt,
            "actual_physics_dt_s": actual_dt,
            "step_dt_s": float(unwrapped.step_dt),
            "decimation": decimation,
            "water_content_pct": int(args.water_content) if ground_mode == "mud" else None,
            "viscous_mode": args.viscous_mode if ground_mode == "mud" else None,
            "mud_dtype": args.mud_dtype if ground_mode == "mud" else None,
            "terrain_removed": terrain_removed,
            "disabled_ground_colliders": disabled_ground,
            "wall_time_s": round(wall_s, 3),
            "num_substeps_recorded": int(sub_arrays["time_s"].shape[0]),
            "num_control_steps_recorded": int(ctrl_arrays["time_s"].shape[0]),
            "contact_mapping_spec": M3_CONTACT_MAPPING_SPEC if ground_mode == "mud" else None,
            "metrics": metrics,
        }
        if ground_mode == "mud" and body_part is not None:
            report["include_ankle_pitch_in_nonfoot_fall"] = bool(args.include_ankle_pitch_in_nonfoot_fall)
            report["ankle_foot_excluded_names"] = body_part["excluded_body_names"]
            report["non_foot_body_names"] = body_part["non_foot_body_names"]
            report["robot_body_names"] = list(robot.body_names)
            report["fall_trigger_details"] = fall_trigger_details
        out_json = out_dir / f"eval_{ground_mode}.json"
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[M3-{ground_mode}] Saved -> {out_json} (ok={ok}, wall={wall_s:.2f}s)", flush=True)
        return report
    except Exception:
        # Always print full traceback BEFORE SimulationApp.close() can terminate the process
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        if sim_ref is None:
            try:
                from isaaclab.sim import SimulationContext
                sim_ref = SimulationContext.instance()
            except Exception:
                sim_ref = None
        safe_close_sim_and_app(sim_ref, simulation_app)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to G1 checkpoint .pt (with sibling params/).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh output directory (or comparison output dir with --compare-only).")
    parser.add_argument("--mode", choices=("paired", "rigid", "mud"), default="paired")
    parser.add_argument("--compare-only", action="store_true", help="Offline paired verification only (no Isaac Sim); requires --rigid-dir and --mud-dir.")
    parser.add_argument("--rigid-dir", type=Path, default=None, help="Existing rigid run directory for --compare-only.")
    parser.add_argument("--mud-dir", type=Path, default=None, help="Existing mud run directory for --compare-only.")
    parser.add_argument("--duration", type=float, default=2.0, help="Replay duration in seconds (e.g. 2.0 or 20.0).")
    parser.add_argument("--physics-dt", type=float, default=0.0003125, help="Physics substep dt in seconds (default 0.0003125; 0.00015625 recommended reference).")
    parser.add_argument("--speed", type=float, default=1.0, help="Forward velocity command in m/s (default 1.0).")
    parser.add_argument("--num-envs", type=int, default=1, help="Parallel environments (default 1).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default 42).")
    parser.add_argument("--water-content", type=int, default=25, choices=(25, 35, 45))
    parser.add_argument("--viscous-mode", choices=("raw_d4a", "implicit_06kg"), default="raw_d4a")
    parser.add_argument("--mud-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--post-fall-tail-s", type=float, default=0.20, help="Seconds to keep recording after fall (excluded from stats).")
    parser.add_argument(
        "--include-ankle-pitch-in-nonfoot-fall",
        action="store_true",
        help="Reproduce legacy M2/S2R2 non-foot fall set that includes left/right ankle_pitch_link.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gui", dest="headless", action="store_false")
    parser.add_argument("--allow-overwrite", action="store_true")
    parser.add_argument("--worker-ground", choices=("rigid", "mud"), default=None, help=argparse.SUPPRESS)
    parser.set_defaults(headless=True)
    return parser.parse_args(argv)


def _launch_worker(args: argparse.Namespace, ground_mode: str, target_dir: Path) -> Tuple[bool, str]:
    target_dir.mkdir(parents=True, exist_ok=True)
    report_path = target_dir / f"eval_{ground_mode}.json"
    if report_path.exists():
        report_path.unlink()

    cmd = [
        sys.executable, "-u", "-m", "mud_GPU_env.eval_g1_mud",
        "--checkpoint", str(args.checkpoint.expanduser().resolve()),
        "--output-dir", str(target_dir),
        "--mode", ground_mode,
        "--worker-ground", ground_mode,
        "--duration", f"{args.duration:g}",
        "--physics-dt", f"{args.physics_dt:.10g}",
        "--speed", f"{args.speed:g}",
        "--num-envs", str(args.num_envs),
        "--seed", str(args.seed),
        "--water-content", str(args.water_content),
        "--viscous-mode", args.viscous_mode,
        "--mud-dtype", args.mud_dtype,
        "--post-fall-tail-s", f"{args.post_fall_tail_s:g}",
        "--device", args.device,
        "--allow-overwrite",
    ]
    if not args.headless:
        cmd.append("--gui")
    if args.include_ankle_pitch_in_nonfoot_fall:
        cmd.append("--include-ankle-pitch-in-nonfoot-fall")

    proc = subprocess.run(cmd, check=False)
    ok, reason, _ = verify_fresh_stage_report(report_path, proc.returncode, pass_key="ok", required_keys=("metrics",))
    return ok, reason


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.compare_only:
        if args.rigid_dir is None or args.mud_dir is None:
            print("[M3-compare] FAIL: --compare-only requires --rigid-dir and --mud-dir", file=sys.stderr, flush=True)
            return 1
        out_dir = args.output_dir.expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        paired = compare_rigid_and_mud_runs(args.rigid_dir.expanduser().resolve(), args.mud_dir.expanduser().resolve())
        out_json = out_dir / "paired_summary.json"
        out_json.write_text(json.dumps(paired, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[M3-compare] Saved paired summary -> {out_json} (ok={paired['ok']})", flush=True)
        return 0 if paired["ok"] else 1

    if args.checkpoint is None:
        print("[M3] FAIL: --checkpoint is required unless --compare-only is set", file=sys.stderr, flush=True)
        return 1

    if args.worker_ground is not None:
        rep = _run_closed_loop_worker(args, args.worker_ground)
        return 0 if rep["ok"] else 1

    out_dir = validate_fresh_output_dir(args.output_dir, allow_overwrite=args.allow_overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in ("rigid", "mud"):
        ok, reason = _launch_worker(args, args.mode, out_dir)
        if not ok:
            print(f"[M3-{args.mode} parent] FAIL: {reason}", file=sys.stderr, flush=True)
            return 1
        return 0

    rigid_dir = out_dir / "rigid"
    mud_dir = out_dir / "mud"
    ok_r, reason_r = _launch_worker(args, "rigid", rigid_dir)
    if not ok_r:
        print(f"[M3-paired parent] rigid FAIL: {reason_r}", file=sys.stderr, flush=True)
        return 1
    ok_m, reason_m = _launch_worker(args, "mud", mud_dir)
    if not ok_m:
        print(f"[M3-paired parent] mud FAIL: {reason_m}", file=sys.stderr, flush=True)
        return 1

    paired = compare_rigid_and_mud_runs(rigid_dir, mud_dir)
    out_json = out_dir / "paired_summary.json"
    out_json.write_text(json.dumps(paired, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[M3-paired] Saved paired summary -> {out_json} (ok={paired['ok']})", flush=True)
    return 0 if paired["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
