"""E4 CPU MuJoCo rigid-ground policy replay for Unitree G1 DualActorCritic checkpoints.

Strictly matches IsaacLab / rsl-rl-lib 3.0.1 inference semantics without requiring IsaacLab:
  - Exact 37-joint PhysX BFS <-> MuJoCo DFS index mapping
  - Exact 146-dim observation frame: [ang_vel(3), gravity(3), cmd(3), q_rel(37), dq(37), prev_exec(61), phase(2)]
  - Exact 5-frame FIFO history buffer (initialized with 5 copies of reset frame)
  - Exact EmpiricalNormalization (eps=1e-2) + fixed command scaling (2.0, 1.0, 1.0) on slice [6:9] + clamp [-10, 10]
  - Exact DualActorCritic MLP (ELU) + position_mean_limit=16.0, gain_mean_limit=256.0
  - Exact G1JointGainAction (soft joint pos limits 0.9, rate-limited Kp/Kd on 12 lower-limb joints)
  - Exact MotionPhase (adaptive period, turn_period=(1.2, 0.8), gate decay 0.30s)
  - Exact MuJoCo implicitfast PD actuators matching PhysX ImplicitActuator
  - Records E3a-compatible substep arrays + backward-diff Newton closure audit
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch
from torch import nn


def _build_mlp(in_dim: int, out_dim: int, hidden_dims: List[int]) -> nn.Sequential:
    layers: List[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.ELU())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class StandaloneDualActor(nn.Module):
    """Exact inference-only reconstruction of go2_gain.learning.DualActorCritic."""

    def __init__(self, state_dict: Dict[str, torch.Tensor]):
        super().__init__()
        frame_dim = int(state_dict["frame_norm._mean"].shape[-1])
        hist_in = int(state_dict["estimator.0.weight"].shape[-1])
        self.frame_dim = frame_dim
        self.history_len = hist_in // frame_dim
        self.latent_dim = (int(state_dict["estimator.4.weight"].shape[0]) - 3) // 2
        self.position_dim = int(state_dict["position_actor.6.weight"].shape[0])
        self.gain_dim = int(state_dict["gain_actor.6.weight"].shape[0])
        self.position_mean_limit = 16.0
        self.gain_mean_limit = 256.0
        self.norm_eps = 1e-2

        self.register_buffer("frame_mean", state_dict["frame_norm._mean"].float().clone())
        self.register_buffer("frame_std", state_dict["frame_norm._std"].float().clone())
        self.register_buffer("cmd_scale", torch.tensor([2.0, 1.0, 1.0], dtype=torch.float32))

        self.estimator = _build_mlp(hist_in, 3 + 2 * self.latent_dim, [256, 128])
        actor_in = frame_dim + 3 + self.latent_dim
        self.position_actor = _build_mlp(actor_in, self.position_dim, [512, 256, 128])
        self.gain_actor = _build_mlp(actor_in, self.gain_dim, [512, 256, 128])

        self._load_sub("estimator", self.estimator, state_dict)
        self._load_sub("position_actor", self.position_actor, state_dict)
        self._load_sub("gain_actor", self.gain_actor, state_dict)
        self.eval()

    @staticmethod
    def _load_sub(prefix: str, mod: nn.Module, sd: Dict[str, torch.Tensor]) -> None:
        sub = {k[len(prefix) + 1:]: v for k, v in sd.items() if k.startswith(prefix + ".")}
        mod.load_state_dict(sub, strict=True)

    def normalize_frames(self, frames: torch.Tensor) -> torch.Tensor:
        norm = (frames - self.frame_mean) / (self.frame_std + self.norm_eps)
        norm = norm.clone()
        norm[..., 6:9] = frames[..., 6:9] / self.cmd_scale
        return norm.clamp(-10.0, 10.0)

    @torch.inference_mode()
    def act_inference(self, policy_frame: torch.Tensor, history_frames: torch.Tensor) -> np.ndarray:
        h_norm = self.normalize_frames(history_frames).reshape(1, -1)
        est = self.estimator(h_norm)
        vel, mean, _ = est.split((3, self.latent_dim, self.latent_dim), dim=-1)
        p_norm = self.normalize_frames(policy_frame)
        feat = torch.cat((p_norm, vel, mean), dim=-1)
        pos_act = self.position_actor(feat).clamp(-self.position_mean_limit, self.position_mean_limit)
        gain_act = self.gain_actor(feat).clamp(-self.gain_mean_limit, self.gain_mean_limit)
        return torch.cat((pos_act, gain_act), dim=-1)[0].cpu().numpy().astype(np.float64)


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _smoothstep(x: float) -> float:
    xc = max(0.0, min(1.0, x))
    return xc * xc * (3.0 - 2.0 * xc)


def _extract_contact_forces_world(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    left_body_id: int,
    right_body_id: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return world-frame contact forces exerted ON (left_foot, right_foot, other_bodies), plus max other norm."""
    fL = np.zeros(3, dtype=np.float64)
    fR = np.zeros(3, dtype=np.float64)
    f_other_by_body: Dict[int, np.ndarray] = {}
    f6 = np.zeros(6, dtype=np.float64)

    for i in range(data.ncon):
        con = data.contact[i]
        mujoco.mj_contactForce(model, data, i, f6)
        # con.frame rows are [normal, t1, t2] in world frame; f6[:3] is force by geom1 ON geom2
        R_c = con.frame.reshape(3, 3)
        f_on_g2_w = R_c.T @ f6[:3]
        b1 = int(model.geom_bodyid[con.geom1])
        b2 = int(model.geom_bodyid[con.geom2])
        # Apply reaction force on each non-world body (world is body 0)
        for bid, f_vec in ((b2, f_on_g2_w), (b1, -f_on_g2_w)):
            if bid == 0:
                continue
            if bid == left_body_id:
                fL += f_vec
            elif bid == right_body_id:
                fR += f_vec
            else:
                if bid not in f_other_by_body:
                    f_other_by_body[bid] = np.zeros(3, dtype=np.float64)
                f_other_by_body[bid] += f_vec

    f_other_net = np.zeros(3, dtype=np.float64)
    other_max_norm = 0.0
    for fv in f_other_by_body.values():
        f_other_net += fv
        other_max_norm = max(other_max_norm, float(np.linalg.norm(fv)))
    return fL, fR, f_other_net, other_max_norm


def run_rigid_replay(
    xml_path: Path,
    meta_path: Path,
    ckpt_path: Path,
    cmd_vx: float = 1.0,
    cmd_vy: float = 0.0,
    cmd_yaw: float = 0.0,
    duration_s: float = 10.0,
    phase_mode: str = "adaptive",
    turn_period_s: Tuple[float, float] = (1.2, 0.8),
    npz_out: Optional[Path] = None,
) -> Dict[str, Any]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor = StandaloneDualActor(ckpt["model_state_dict"])

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    dt = float(meta["physics_dt_s"])
    decimation = int(meta["decimation"])
    step_dt = dt * decimation
    model.opt.timestep = dt

    isaac_to_mj = np.array(meta["isaac_to_mj"], dtype=np.int64)
    lower_ids = np.array(meta["lower_limb_gain_ids_isaac"], dtype=np.int64)
    q_def_isaac = np.array(meta["default_joint_pos_isaac"], dtype=np.float64)
    base_kp_isaac = np.array(meta["base_kp_isaac"], dtype=np.float64)
    base_kd_isaac = np.array(meta["base_kd_isaac"], dtype=np.float64)
    soft_lo = np.array(meta["soft_joint_pos_low_isaac"], dtype=np.float64)
    soft_hi = np.array(meta["soft_joint_pos_high_isaac"], dtype=np.float64)

    left_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    right_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    torso_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    total_mass = float(np.sum(model.body_mass))
    g_val = abs(float(model.opt.gravity[2]))

    # Initialize state
    mujoco.mj_resetData(model, data)
    data.qpos[:3] = meta["init_root_pos"]
    data.qpos[3:7] = meta["init_root_quat_wxyz"]
    for i_isaac, i_mj in enumerate(isaac_to_mj):
        data.qpos[7 + i_mj] = q_def_isaac[i_isaac]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    # Action & gain state
    kp_lower = base_kp_isaac[lower_ids].copy()
    kd_lower = base_kd_isaac[lower_ids].copy()
    q_ref_isaac = q_def_isaac.copy()
    executed_action = np.zeros(37 + 24, dtype=np.float64)

    # MotionPhase state
    phase = 0.0
    gate = 0.0
    cmd = np.array([cmd_vx, cmd_vy, cmd_yaw], dtype=np.float64)

    def _build_obs_frame() -> np.ndarray:
        R_root = _quat_wxyz_to_rotmat(data.qpos[3:7])
        # MuJoCo freejoint qvel[3:6] is angular velocity in BODY (local) frame!
        ang_vel_b = data.qvel[3:6].copy()
        proj_grav = R_root.T @ np.array([0.0, 0.0, -1.0])
        q_rel = data.qpos[7:][isaac_to_mj] - q_def_isaac
        dq = data.qvel[6:][isaac_to_mj]
        ang = math.tau * phase
        phase_obs = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)
        return np.concatenate([ang_vel_b, proj_grav, cmd, q_rel, dq, executed_action, phase_obs])

    init_frame = _build_obs_frame()
    history_buf = np.tile(init_frame[None, :], (actor.history_len, 1))

    n_policy_steps = int(round(duration_s / step_dt))
    n_substeps = n_policy_steps * decimation

    times = np.zeros(n_substeps, dtype=np.float64)
    valid = np.zeros((n_substeps, 1), dtype=bool)
    mass_arr = np.full((n_substeps, 1), total_mass, dtype=np.float64)
    foot_forces_w = np.zeros((n_substeps, 1, 2, 3), dtype=np.float64)
    other_net_force_w = np.zeros((n_substeps, 1, 3), dtype=np.float64)
    other_force_max_norm = np.zeros((n_substeps, 1), dtype=np.float64)
    com_vel_w = np.zeros((n_substeps, 1, 3), dtype=np.float64)
    foot_pos_w = np.zeros((n_substeps, 1, 2, 3), dtype=np.float64)
    foot_quat_wxyz = np.zeros((n_substeps, 1, 2, 4), dtype=np.float64)
    root_pos_w = np.zeros((n_substeps, 3), dtype=np.float64)
    root_vx_b = np.zeros(n_substeps, dtype=np.float64)

    sub_idx = 0
    terminated = False
    term_reason = "none"

    for pstep in range(n_policy_steps):
        frame = _build_obs_frame()
        if pstep > 0:
            history_buf[:-1] = history_buf[1:]
            history_buf[-1] = frame

        raw_act = actor.act_inference(
            torch.from_numpy(frame[None, :]).float(),
            torch.from_numpy(history_buf[None, :, :]).float(),
        )
        pos_act = raw_act[:37]
        a_kp = raw_act[37:49]
        a_kd = raw_act[49:61]

        # G1JointGainAction.process_actions
        q_ref_isaac = np.clip(q_def_isaac + 0.5 * pos_act, soft_lo, soft_hi)
        kp_tgt = np.clip(base_kp_isaac[lower_ids] + 0.5 * a_kp, 0.5 * base_kp_isaac[lower_ids], 1.5 * base_kp_isaac[lower_ids])
        kd_tgt = np.clip(base_kd_isaac[lower_ids] + 0.5 * a_kd, 0.5 * base_kd_isaac[lower_ids], 1.5 * base_kd_isaac[lower_ids])
        kp_lower = np.clip(kp_tgt, kp_lower - 1.0, kp_lower + 1.0)
        kd_lower = np.clip(kd_tgt, kd_lower - 0.1, kd_lower + 0.1)

        executed_action[:37] = (q_ref_isaac - q_def_isaac) / 0.5
        executed_action[37:49] = (kp_lower - base_kp_isaac[lower_ids]) / 0.5
        executed_action[49:61] = (kd_lower - base_kd_isaac[lower_ids]) / 0.5

        # Write implicit PD targets & variable lower-limb gains to MuJoCo actuators
        for i_isaac, i_mj in enumerate(isaac_to_mj):
            data.ctrl[i_mj] = q_ref_isaac[i_isaac]
        for k_loc, i_isaac in enumerate(lower_ids):
            i_mj = int(isaac_to_mj[i_isaac])
            model.actuator_gainprm[i_mj, 0] = kp_lower[k_loc]
            model.actuator_biasprm[i_mj, 1] = -kp_lower[k_loc]
            model.actuator_biasprm[i_mj, 2] = -kd_lower[k_loc]

        for _ in range(decimation):
            mujoco.mj_step(model, data)
            # Extract contact forces from the step just integrated, then refresh post-step kinematics/COM vel
            fL, fR, f_oth, oth_max = _extract_contact_forces_world(model, data, left_bid, right_bid)
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_comVel(model, data)
            mujoco.mj_subtreeVel(model, data)
            # Total COM velocity in world frame: subtree_linvel[pelvis_bid] (pelvis is root of robot subtree)
            v_com = data.subtree_linvel[pelvis_bid].copy()
            R_root = _quat_wxyz_to_rotmat(data.qpos[3:7])
            v_root_b = R_root.T @ data.qvel[:3]

            times[sub_idx] = (sub_idx + 1) * dt
            valid[sub_idx, 0] = True
            foot_forces_w[sub_idx, 0, 0] = fL
            foot_forces_w[sub_idx, 0, 1] = fR
            other_net_force_w[sub_idx, 0] = f_oth
            other_force_max_norm[sub_idx, 0] = oth_max
            com_vel_w[sub_idx, 0] = v_com
            foot_pos_w[sub_idx, 0, 0] = data.xpos[left_bid]
            foot_pos_w[sub_idx, 0, 1] = data.xpos[right_bid]
            foot_quat_wxyz[sub_idx, 0, 0] = data.xquat[left_bid]
            foot_quat_wxyz[sub_idx, 0, 1] = data.xquat[right_bid]
            root_pos_w[sub_idx] = data.qpos[:3]
            root_vx_b[sub_idx] = v_root_b[0]
            sub_idx += 1

            # Check termination (torso contact > 1 N or pelvis collapsed < 0.35 m)
            if oth_max > 1.0 or data.qpos[2] < 0.35:
                terminated = True
                term_reason = "torso_contact" if oth_max > 1.0 else "root_height_collapse"
                break

        if terminated:
            break

        # Advance MotionPhase after physics step (matching g1_gain.motion.MotionPhase)
        trans = math.hypot(cmd_vx, cmd_vy)
        mag = max(trans, abs(cmd_yaw))
        g_now = _smoothstep((mag - 0.05) / 0.20)
        if phase_mode == "fixed":
            period = 0.8
        else:
            walk_p = 1.2 - 0.4 * max(0.0, min(1.0, trans / 2.0))
            turn_p = turn_period_s[0] + (turn_period_s[1] - turn_period_s[0]) * max(0.0, min(1.0, abs(cmd_yaw)))
            period = walk_p if trans > 0.05 else turn_p
        phase = (phase + step_dt * g_now / period) % 1.0
        gate = max(g_now, max(0.0, gate - step_dt / 0.30))

    # Compute summary & backward-diff Newton closure residual
    n_valid = sub_idx
    t_v = times[:n_valid]
    f_tot_z = foot_forces_w[:n_valid, 0, 0, 2] + foot_forces_w[:n_valid, 0, 1, 2] + other_net_force_w[:n_valid, 0, 2]
    vz = com_vel_w[:n_valid, 0, 2]
    az = np.zeros_like(vz)
    if n_valid >= 2:
        az[1:] = (vz[1:] - vz[:-1]) / dt
    newton_res_z = f_tot_z - total_mass * (g_val + az)
    steady = t_v >= 1.0

    summary = {
        "checkpoint": ckpt_path.parent.parent.name + "/" + ckpt_path.name,
        "cmd_vx_mps": cmd_vx,
        "duration_target_s": duration_s,
        "survived_s": round(float(n_valid * dt), 4),
        "terminated": terminated,
        "term_reason": term_reason,
        "steady_mean_vx_b_mps": round(float(np.mean(root_vx_b[:n_valid][steady])), 4) if np.any(steady) else 0.0,
        "steady_mean_root_z_m": round(float(np.mean(root_pos_w[:n_valid, 2][steady])), 4) if np.any(steady) else 0.0,
        "steady_max_Fz_L_N": round(float(np.max(foot_forces_w[:n_valid, 0, 0, 2][steady])), 3) if np.any(steady) else 0.0,
        "steady_max_Fz_R_N": round(float(np.max(foot_forces_w[:n_valid, 0, 1, 2][steady])), 3) if np.any(steady) else 0.0,
        "newton_bwd_rms_steady_N": round(float(np.sqrt(np.mean(newton_res_z[steady & (np.arange(n_valid) > 0)] ** 2))), 4) if np.any(steady) else 0.0,
    }

    if npz_out is not None:
        npz_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_out,
            time_s=times[:n_valid],
            dt_s=np.full(n_valid, dt, dtype=np.float64),
            valid=valid[:n_valid],
            total_mass_kg=mass_arr[:n_valid],
            foot_forces_w=foot_forces_w[:n_valid],
            other_net_force_w=other_net_force_w[:n_valid],
            other_force_max_norm=other_force_max_norm[:n_valid],
            com_vel_w=com_vel_w[:n_valid],
            foot_pos_w=foot_pos_w[:n_valid],
            foot_quat_wxyz=foot_quat_wxyz[:n_valid],
            root_pos_w=root_pos_w[:n_valid],
            root_vx_b=root_vx_b[:n_valid],
        )
        meta_out = npz_out.with_name(npz_out.stem + "_meta.json")
        meta_out.write_text(json.dumps({
            "simulator": "mujoco_cpu_rigid",
            "mujoco_version": mujoco.__version__,
            "physics_dt_s": dt,
            "decimation": decimation,
            "gravity_mps2": [0.0, 0.0, -g_val],
            "summary": summary,
        }, indent=2), encoding="utf-8")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run E4 MuJoCo CPU rigid-ground G1 policy replay.")
    parser.add_argument("--xml", type=Path, default=Path(__file__).resolve().parent / "generated" / "g1_minimal_rigid.xml")
    parser.add_argument("--meta", type=Path, default=Path(__file__).resolve().parent / "generated" / "g1_mjcf_meta.json")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--vx", type=float, default=1.0)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--npz-out", type=Path, default=None)
    args = parser.parse_args()

    res = run_rigid_replay(
        xml_path=args.xml, meta_path=args.meta, ckpt_path=args.ckpt,
        cmd_vx=args.vx, duration_s=args.duration, npz_out=args.npz_out,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
