"""Portable Isaac Lab physics-substep foot-force & whole-body COM collector for G1 (E3a).

Designed to run on a GPU server via:
    bash lets_go.sh -- bash script/collect_g1_mud_loads.sh \
        --checkpoint runs/archive/g1/09-g1-joint-motion/seed42_20261213-025230/model_699.pt \
        --output-dir runs/muddy_model_CPU_results/E1_E5/E3a_server_loads/exp09_m699 \
        --speeds 0.5 1.0 2.0 --num-envs 4 --duration 8.0 --seed 42

Core SubstepForceCollector and helper functions are pure PyTorch/NumPy and can be
unit-tested locally without Isaac Sim / IsaacLab installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure both repo/src and repo/script are importable regardless of cwd
REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (REPO_ROOT / "src", REPO_ROOT / "script"):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)


FOOT_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")


def resolve_body_and_sensor_indices(
    robot_body_names: Sequence[str],
    sensor_body_names: Sequence[str],
    foot_names: Sequence[str] = FOOT_BODY_NAMES,
) -> Dict[str, Any]:
    """Resolve and strictly separate robot body indices vs contact-sensor body indices."""
    robot_list = list(robot_body_names)
    sensor_list = list(sensor_body_names)
    foot_body_ids = []
    foot_sensor_ids = []
    for name in foot_names:
        if name not in robot_list:
            raise ValueError(f"Foot body {name!r} not found in robot.body_names")
        if name not in sensor_list:
            raise ValueError(f"Foot body {name!r} not found in contact sensor.body_names")
        foot_body_ids.append(robot_list.index(name))
        foot_sensor_ids.append(sensor_list.index(name))
    other_sensor_ids = [i for i in range(len(sensor_list)) if i not in foot_sensor_ids]
    return {
        "foot_names": list(foot_names),
        "foot_body_ids": foot_body_ids,
        "foot_sensor_ids": foot_sensor_ids,
        "other_sensor_ids": other_sensor_ids,
        "other_sensor_names": [sensor_list[i] for i in other_sensor_ids],
    }


def compute_mass_weighted_com(
    body_masses: Any,
    body_com_pos_w: Any,
    body_com_lin_vel_w: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute whole-body mass-weighted COM position and velocity independent of contact forces.

    Args:
        body_masses: shape (num_envs, num_bodies) or (num_bodies,)
        body_com_pos_w: shape (num_envs, num_bodies, 3)
        body_com_lin_vel_w: shape (num_envs, num_bodies, 3)

    Returns:
        (com_pos_w [E, 3], com_vel_w [E, 3], total_mass [E]) as float64 numpy arrays.
    """
    m = np.asarray(body_masses.detach().cpu().numpy() if hasattr(body_masses, "detach") else body_masses, dtype=np.float64)
    pos = np.asarray(body_com_pos_w.detach().cpu().numpy() if hasattr(body_com_pos_w, "detach") else body_com_pos_w, dtype=np.float64)
    vel = np.asarray(body_com_lin_vel_w.detach().cpu().numpy() if hasattr(body_com_lin_vel_w, "detach") else body_com_lin_vel_w, dtype=np.float64)
    if m.ndim == 1:
        m = np.broadcast_to(m[None, :], pos.shape[:2])
    total_mass = np.sum(m, axis=1)
    if np.any(total_mass <= 0.0) or not np.all(np.isfinite(total_mass)):
        raise ValueError(f"Invalid total robot mass: {total_mass}")
    w = m / total_mass[:, None]
    com_pos = np.einsum("eb,ebc->ec", w, pos)
    com_vel = np.einsum("eb,ebc->ec", w, vel)
    return com_pos, com_vel, total_mass


def quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    """Convert PhysX xyzw quaternion array (..., 4) to IsaacLab wxyz convention."""
    q = np.asarray(q_xyzw, dtype=np.float64)
    return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)


def quat_wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert IsaacLab wxyz quaternion array (..., 4) to PhysX xyzw convention."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)


def _to_np(x: Any, dtype=np.float64) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy().astype(dtype, copy=True)
    return np.asarray(x, dtype=dtype).copy()


class SubstepForceCollector:
    """Wraps `env.unwrapped.scene.update` to record physics-substep forces & COM before reset.

    Sampling happens strictly inside `scene.update(dt=physics_dt)` during an active `env.step()`
    call (when `recording_enabled` is True), ensuring:
    1. Every physics substep (decimation substeps per control step) is captured after `sim.step()`
       and `scene.update()`, strictly BEFORE `termination_manager` and `_reset_idx()`.
    2. Calls to `scene.update()` during `env.reset()` or `_reset_idx()` are NOT recorded.
    """

    def __init__(self, unwrapped_env: Any, sensor_name: str = "contact_forces"):
        self.env = unwrapped_env
        self.scene = unwrapped_env.scene
        self.robot = self.scene["robot"]
        self.sensor = self.scene.sensors[sensor_name]
        self.sensor_name = sensor_name

        self.indices = resolve_body_and_sensor_indices(
            self.robot.body_names, self.sensor.body_names, FOOT_BODY_NAMES
        )
        self.physics_dt = float(getattr(unwrapped_env, "physics_dt", unwrapped_env.cfg.sim.dt))
        self.step_dt = float(getattr(unwrapped_env, "step_dt", self.physics_dt * unwrapped_env.cfg.decimation))
        self.decimation = int(unwrapped_env.cfg.decimation)
        self.sensor_update_period = float(getattr(getattr(self.sensor, "cfg", None), "update_period", 0.0))

        self._orig_scene_update = self.scene.update
        self._installed = False
        self._recording_enabled = False
        self._sim_time_s = 0.0
        self._current_control_step = -1
        self._substep_in_control = 0
        self._current_action: Optional[np.ndarray] = None
        self._current_command: Optional[np.ndarray] = None
        self._buffers: List[Dict[str, np.ndarray]] = []

    def install(self) -> None:
        if self._installed:
            return

        def wrapped_update(dt: float):
            out = self._orig_scene_update(dt)
            if self._recording_enabled and self._substep_in_control < self.decimation:
                self._capture_substep(float(dt))
                if self._substep_in_control >= self.decimation:
                    # Stop recording immediately after decimation physics substeps so any
                    # scene.update() triggered inside env.step()'s _reset_idx() is ignored.
                    self._recording_enabled = False
            return out

        self.scene.update = wrapped_update
        self._installed = True

    def uninstall(self) -> None:
        if self._installed:
            self.scene.update = self._orig_scene_update
            self._installed = False
            self._recording_enabled = False

    def begin_control_step(
        self,
        control_step: int,
        action: Any,
        command: Any,
    ) -> None:
        self._current_control_step = int(control_step)
        self._substep_in_control = 0
        self._current_action = _to_np(action, np.float32)
        self._current_command = _to_np(command, np.float32)
        self._recording_enabled = True

    def end_control_step(self, active_mask: Any, terminated_mask: Any, timeout_mask: Any) -> int:
        """Disable recording, assert exact decimation count, and attach step-level masks."""
        self._recording_enabled = False
        n_captured = self._substep_in_control
        if n_captured != self.decimation:
            raise RuntimeError(
                f"Expected exactly decimation={self.decimation} substeps in control step "
                f"{self._current_control_step}, captured {n_captured}"
            )
        act_np = _to_np(active_mask, bool)
        term_np = _to_np(terminated_mask, bool)
        tout_np = _to_np(timeout_mask, bool)
        for rec in self._buffers[-n_captured:]:
            rec["valid"] = act_np.copy()
            rec["terminated"] = term_np.copy()
            rec["time_out"] = tout_np.copy()
        return n_captured

    def _capture_substep(self, dt: float) -> None:
        self._sim_time_s += dt
        self._substep_in_control += 1

        rdata = self.robot.data
        sdata = self.sensor.data
        f_sids = self.indices["foot_sensor_ids"]
        o_sids = self.indices["other_sensor_ids"]
        f_bids = self.indices["foot_body_ids"]

        net_f = _to_np(sdata.net_forces_w, np.float64)  # (E, S, 3)
        foot_forces_w = net_f[:, f_sids, :]             # (E, 2, 3)
        if len(o_sids) > 0:
            other_net_force_w = np.sum(net_f[:, o_sids, :], axis=1)  # (E, 3)
            other_force_max_norm = np.max(np.linalg.norm(net_f[:, o_sids, :], axis=-1), axis=1)  # (E,)
        else:
            other_net_force_w = np.zeros((net_f.shape[0], 3), dtype=np.float64)
            other_force_max_norm = np.zeros((net_f.shape[0],), dtype=np.float64)

        # Whole-body mass-weighted COM (independent of contact forces)
        body_com_pos = rdata.body_com_pos_w if hasattr(rdata, "body_com_pos_w") else rdata.body_pos_w
        body_com_vel = rdata.body_com_lin_vel_w if hasattr(rdata, "body_com_lin_vel_w") else rdata.body_lin_vel_w
        com_pos_w, com_vel_w, total_mass = compute_mass_weighted_com(
            rdata.default_mass, body_com_pos, body_com_vel
        )

        # Foot link poses & velocities (IsaacLab quaternion convention: wxyz)
        body_pos = rdata.body_link_pos_w if hasattr(rdata, "body_link_pos_w") else rdata.body_pos_w
        body_quat = rdata.body_link_quat_w if hasattr(rdata, "body_link_quat_w") else rdata.body_quat_w
        body_vel = rdata.body_link_lin_vel_w if hasattr(rdata, "body_link_lin_vel_w") else rdata.body_lin_vel_w
        body_ang_vel = rdata.body_link_ang_vel_w if hasattr(rdata, "body_link_ang_vel_w") else rdata.body_ang_vel_w

        foot_pos_w = _to_np(body_pos, np.float64)[:, f_bids, :]
        foot_quat_wxyz = _to_np(body_quat, np.float64)[:, f_bids, :]
        foot_lin_vel_w = _to_np(body_vel, np.float64)[:, f_bids, :]
        foot_ang_vel_w = _to_np(body_ang_vel, np.float64)[:, f_bids, :]

        root_pos_w = _to_np(rdata.root_pos_w, np.float64)
        root_quat_wxyz = _to_np(rdata.root_quat_w, np.float64)
        root_lin_vel_w = _to_np(rdata.root_lin_vel_w, np.float64)
        root_ang_vel_w = _to_np(rdata.root_ang_vel_w, np.float64)
        joint_pos = _to_np(rdata.joint_pos, np.float32)
        joint_vel = _to_np(rdata.joint_vel, np.float32)

        self._buffers.append({
            "time_s": np.array(self._sim_time_s, dtype=np.float64),
            "dt_s": np.array(dt, dtype=np.float64),
            "control_step": np.array(self._current_control_step, dtype=np.int32),
            "substep_idx": np.array(self._substep_in_control - 1, dtype=np.int32),
            "foot_forces_w": foot_forces_w,
            "other_net_force_w": other_net_force_w,
            "other_force_max_norm": other_force_max_norm,
            "com_pos_w": com_pos_w,
            "com_vel_w": com_vel_w,
            "total_mass_kg": total_mass,
            "foot_pos_w": foot_pos_w,
            "foot_quat_wxyz": foot_quat_wxyz,
            "foot_lin_vel_w": foot_lin_vel_w,
            "foot_ang_vel_w": foot_ang_vel_w,
            "root_pos_w": root_pos_w,
            "root_quat_wxyz": root_quat_wxyz,
            "root_lin_vel_w": root_lin_vel_w,
            "root_ang_vel_w": root_ang_vel_w,
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
            "action": self._current_action.copy(),
            "command": self._current_command.copy(),
        })

    def stack_arrays(self) -> Dict[str, np.ndarray]:
        if not self._buffers:
            raise RuntimeError("No substeps were captured.")
        keys = list(self._buffers[0].keys())
        out = {k: np.stack([b[k] for b in self._buffers], axis=0) for k in keys}
        # Also provide finite-difference COM acceleration on valid continuous segments
        dt = float(np.median(out["dt_s"]))
        com_vel = out["com_vel_w"]  # (T, E, 3)
        com_acc = np.zeros_like(com_vel)
        if len(com_vel) >= 2:
            com_acc[1:] = (com_vel[1:] - com_vel[:-1]) / dt
            com_acc[0] = com_acc[1]
        out["com_acc_fd_w"] = com_acc
        return out


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_speed(
    args: argparse.Namespace,
    speed: float,
    app: Any,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Run one speed scenario in Isaac Lab and capture physics-substep forces & COM."""
    import torch
    from g1_baseline import configure_forward_replay, make_env
    from gain_run import restore_configs
    from go2_gain.learning import GainRunner

    cfg, agent = restore_configs(args.checkpoint)
    configure_forward_replay(cfg, speed, args.duration)
    # Ensure contact sensor updates every physics substep (0.0 -> every physics_dt)
    if hasattr(cfg.scene, "contact_forces"):
        orig_period = getattr(cfg.scene.contact_forces, "update_period", 0.0)
        if orig_period > cfg.sim.dt + 1e-9:
            cfg.scene.contact_forces.update_period = 0.0

    env = make_env(args, cfg, agent)
    collector = SubstepForceCollector(env.unwrapped, sensor_name="contact_forces")
    collector.install()
    try:
        runner = GainRunner(env, agent, log_dir=None, device=args.device)
        runner.load(str(args.checkpoint), load_optimizer=False, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)

        obs = env.get_observations()
        active = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
        fallen = torch.zeros_like(active)
        auto_reset_seen = torch.zeros_like(active)
        max_steps = int(round(args.duration / env.unwrapped.step_dt))

        with torch.inference_mode():
            for step_idx in range(max_steps):
                if not app.is_running():
                    raise RuntimeError("Simulator closed during E3a load collection")
                actions = policy(obs)
                command = env.unwrapped.command_manager.get_command("base_velocity")
                collector.begin_control_step(step_idx, actions, command)
                obs, _, done, _ = env.step(actions)
                term = env.unwrapped.reset_terminated
                tout = env.unwrapped.reset_time_outs
                collector.end_control_step(active, term, tout)

                fallen |= active & term
                auto_reset_seen |= active & done.bool()
                active &= ~done.bool()
                if not active.any():
                    break

        arrays = collector.stack_arrays()
        rdata = env.unwrapped.scene["robot"].data
        body_masses_env0 = _to_np(rdata.default_mass[0], np.float64)
        meta = {
            "speed_cmd_mps": float(speed),
            "duration_s": float(args.duration),
            "num_envs": int(env.num_envs),
            "seed": int(args.seed),
            "device": str(args.device),
            "physics_dt_s": collector.physics_dt,
            "step_dt_s": collector.step_dt,
            "decimation": collector.decimation,
            "sensor_update_period_s": collector.sensor_update_period,
            "quat_convention": "wxyz_isaaclab (PhysX internal xyzw converted by IsaacLab)",
            "gravity_mps2": [float(v) for v in getattr(cfg.sim, "gravity", (0.0, 0.0, -9.81))],
            "robot_body_names": list(env.unwrapped.scene["robot"].body_names),
            "robot_joint_names": list(env.unwrapped.scene["robot"].joint_names),
            "sensor_body_names": list(env.unwrapped.scene.sensors["contact_forces"].body_names),
            "indices": collector.indices,
            "body_masses_kg_env0": [round(float(x), 6) for x in body_masses_env0],
            "total_mass_kg_env0": round(float(np.sum(body_masses_env0)), 6),
            "foot_geometry_note": "G1 ankle_roll_link contact sensor forces; sole bounding box to be cross-checked from g1_minimal.usd",
            "usd_path_used": str(getattr(cfg.scene.robot.spawn, "usd_path", "")),
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": _file_sha256(args.checkpoint),
            "completed_envs": int((~fallen).sum().item()),
            "fallen_envs": int(fallen.sum().item()),
            "num_substeps_captured": int(arrays["time_s"].shape[0]),
        }
        return meta, arrays
    finally:
        collector.uninstall()
        env.close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to G1 .pt checkpoint (sibling params/ required).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write raw npz and metadata json.")
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.5, 1.0, 2.0], help="Forward speeds in m/s.")
    parser.add_argument("--num-envs", type=int, default=4, help="Parallel environments per speed.")
    parser.add_argument("--duration", type=float, default=8.0, help="Replay duration in seconds.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default="cuda:0", help="Simulator and policy device.")
    parser.add_argument("--gui", dest="headless", action="store_false", help="Run with GUI (default headless).")
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test: speeds=[0.5], num_envs=2, duration=2.0s.")
    parser.set_defaults(headless=True)
    args = parser.parse_args(argv)
    if args.smoke:
        args.speeds = [0.5]
        args.num_envs = 2
        args.duration = 2.0
    if args.num_envs < 1 or args.duration <= 0.0:
        raise ValueError("num_envs must be >= 1 and duration > 0.")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    from gain_run import launch, save_json
    from validate_g1_loads import validate_dataset

    launcher = launch(args)
    app = launcher.app
    manifest = {"checkpoint": str(args.checkpoint.resolve()), "scenarios": []}
    try:
        import isaaclab_tasks  # noqa: F401 - register Isaac Lab gym tasks
        from isaacsim.core.utils.stage import create_new_stage

        for idx, spd in enumerate(args.speeds):
            if idx > 0:
                create_new_stage()
            tag = f"steady_{spd:g}"
            meta, arrays = collect_speed(args, spd, app)
            npz_path = out_dir / f"{tag}.npz"
            meta_path = out_dir / f"{tag}_meta.json"
            np.savez_compressed(npz_path, **arrays)
            save_json(meta_path, meta)
            report = validate_dataset(npz_path, meta_path)
            save_json(out_dir / f"{tag}_validation.json", report)
            manifest["scenarios"].append({
                "tag": tag, "npz": str(npz_path), "meta": str(meta_path),
                "validation_passed": report["passed"],
            })
            print(f"[E3a] {tag}: substeps={meta['num_substeps_captured']}, "
                  f"completed={meta['completed_envs']}/{meta['num_envs']}, "
                  f"val_pass={report['passed']}", flush=True)
        save_json(out_dir / "manifest.json", manifest)
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
