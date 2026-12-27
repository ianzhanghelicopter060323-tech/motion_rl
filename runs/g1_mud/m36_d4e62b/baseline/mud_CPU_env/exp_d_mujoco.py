"""Experiment D: CPU MuJoCo cross-diagnosis separating physics integration, mud feedback, and policy feedback.

Sub-experiments (all on `g1_minimal_mud_noground.xml`, no rigid ground, no hard bottom,
initial state from M3 `runs/g1_mud/m3_d71ea9/mud_final/control_steps.npz`, base init vel = 0,
command = [1.0, 0.0, 0.0], 20 ms control cycle, dt in {5, 2.5, 1.25, 0.625, 0.3125, 0.15625, 0.078125} ms):
  - D0: No mud, no ground, fixed first M3 action for 20 ms (1 control cycle) — pure physics/PD dt sensitivity
        and COM gravity impulse closure (explicitly NOT walking).
  - D1: Fixed archived 20 M3 actions (0.40 s) + W25 raw D4-A mud force (no 0.6 kg approx, CPU float64).
        Verifies identical PD target & gain trajectories across all dt levels.
  - D2: Closed-loop Exp09 `model_699.pt` CPU policy (0.40 s) + W25 raw D4-A mud force,
        generating fresh 146-dim observations and 5-frame FIFO history from live MuJoCo state.

Time layering & MuJoCo force application contract:
  - Exactly ONE mud step and ONE `xfrc_applied` write per physics substep:
      * Step-start state (at t_start = k * dt): link origin `xpos`, orientation `xquat`, true COM `xipos`,
        and world-frame COM velocity (`mj_objectVelocity(..., flg_local=0)` -> [omega_w, v_com_w]).
      * Wrench `(F_total_w, tau_total_w)` computed about `xipos` and applied via `data.xfrc_applied[bid]`.
      * Step-end state (at t_end = (k + 1) * dt): `root_pos_w`, `foot_link_pos_w`, `foot_link_quat_wxyz`,
        `com_vel_w` recorded after `mj_step` + kinematics/COM refresh.
  - Known MuJoCo vs Isaac Lab differences (documented, never altering frozen models):
      MuJoCo uses `implicitfast` generalized-coordinate integration and joint-space actuators,
      whereas Isaac Lab uses PhysX TGS with articulation drives and float32 GPU pipelines.
      Therefore Experiment D is a decoupled cross-diagnosis, NOT a substitute for Isaac Lab re-verification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch

from mud_GPU_env.batched_foot import BatchedDualFootMudModel, quat_wxyz_to_rotmat
from mud_GPU_env.params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL, UnresolvedAssumptions
from mud_CPU_env.metrics import DEFAULT_DT_MS, sanitize_json_value

# Reuse frozen StandaloneDualActor without modifying it
_E4_DIR = str(Path(__file__).resolve().parent.parent / "muddy_model_CPU_test" / "e4_mujoco")
if _E4_DIR not in sys.path:
    sys.path.insert(0, _E4_DIR)

from policy_replay import StandaloneDualActor, _quat_wxyz_to_rotmat, _smoothstep  # type: ignore  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_XML_PATH = REPO_ROOT / "src/muddy_model_CPU_test/e4_mujoco/generated/g1_minimal_mud_noground.xml"
DEFAULT_META_PATH = REPO_ROOT / "src/muddy_model_CPU_test/e4_mujoco/generated/g1_mjcf_meta.json"
DEFAULT_M3_CONTROL_NPZ = REPO_ROOT / "runs/g1_mud/m3_d71ea9/mud_final/control_steps.npz"
DEFAULT_CKPT_PATH = REPO_ROOT / "runs/archive/g1/09-g1-joint-motion/seed42_20261213-025230/model_699.pt"

CONTROL_DT_S = 0.020
D_M3_GATES: Dict[str, float] = {
    "max_sinkage_diff_mm": 1.0,
    "max_net_impulse_rel_diff": 0.02,
    "max_peak_force_rel_diff": 0.05,
    "max_final_pelvis_z_diff_mm": 2.0,
    "max_last_0p2s_std_N": 40.0,
    "halving_ratio_tol": 1e-6,
}


def audit_mujoco_model(xml_path: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Verify XML mass, joint mapping, no rigid ground collision, and no hard bottom."""
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    total_mass = float(np.sum(model.body_mass))
    meta_mass = float(meta["total_mass_kg"])
    if abs(total_mass - meta_mass) > 1e-3:
        raise ValueError(f"XML mass {total_mass:.6f} != meta {meta_mass:.6f}")

    mj_joint_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(1, model.njnt)  # skip freejoint 0
    ]
    if mj_joint_names != list(meta["mjcf_joint_order"]):
        raise ValueError("MJCF joint order does not match g1_mjcf_meta.json")

    plane_collisions = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == 0 or model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            if int(model.geom_contype[g]) != 0 or int(model.geom_conaffinity[g]) != 0:
                plane_collisions.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g))
    if plane_collisions:
        raise ValueError(f"Unexpected rigid ground collision geoms enabled: {plane_collisions}")

    return {
        "xml_path": str(xml_path),
        "total_mass_kg": total_mass,
        "num_hinge_joints": len(mj_joint_names),
        "integrator_code": int(model.opt.integrator),
        "gravity_z": float(model.opt.gravity[2]),
        "rigid_ground_collision_enabled": False,
        "hard_bottom_z_m": None,
    }


def check_archived_policy_replay_parity(
    control_npz_path: Path = DEFAULT_M3_CONTROL_NPZ,
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    n_steps: int = 20,
) -> Dict[str, Any]:
    """Verify StandaloneDualActor CPU replay on archived M3 obs_policy/obs_history matches archived actions < 1e-4."""
    c = np.load(control_npz_path, allow_pickle=False)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor = StandaloneDualActor(ckpt["model_state_dict"])
    per_step_max_err = []
    for k in range(n_steps):
        act = actor.act_inference(
            torch.from_numpy(c["obs_policy"][k : k + 1, 0]).float(),
            torch.from_numpy(c["obs_history"][k : k + 1, 0]).float(),
        )
        err = float(np.max(np.abs(act - c["action"][k, 0])))
        per_step_max_err.append(err)
    return {
        "n_steps_checked": n_steps,
        "max_abs_action_err": max(per_step_max_err),
        "step0_action_err": per_step_max_err[0],
        "pass_1e4_threshold": max(per_step_max_err) < 1e-4,
    }


def _reset_to_m3_init(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    meta: Dict[str, Any],
    m3_init: Dict[str, np.ndarray],
) -> None:
    """Reset MuJoCo to exact M3 archived initial pose & joint state with zero base velocity."""
    isaac_to_mj = np.asarray(meta["isaac_to_mj"], dtype=np.int64)
    mujoco.mj_resetData(model, data)
    data.xfrc_applied[:] = 0.0
    data.qpos[:3] = m3_init["init_root_pos_w"]
    data.qpos[3:7] = m3_init["init_root_quat_wxyz"]
    for i_isaac, i_mj in enumerate(isaac_to_mj):
        data.qpos[7 + int(i_mj)] = float(m3_init["init_joint_pos"][i_isaac])
    data.qvel[:6] = 0.0  # Base initial velocity explicitly zero per legacy config
    for i_isaac, i_mj in enumerate(isaac_to_mj):
        data.qvel[6 + int(i_mj)] = float(m3_init["init_joint_vel"][i_isaac])
    mujoco.mj_forward(model, data)
    mujoco.mj_subtreeVel(model, data)


def _apply_g1_action_to_mujoco(
    raw_act: np.ndarray,
    kp_lower: np.ndarray,
    kd_lower: np.ndarray,
    q_def_isaac: np.ndarray,
    base_kp_isaac: np.ndarray,
    base_kd_isaac: np.ndarray,
    soft_lo: np.ndarray,
    soft_hi: np.ndarray,
    lower_ids: np.ndarray,
    isaac_to_mj: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply G1JointGainAction (clipping + gain rate-limiting) and write to MuJoCo actuators."""
    pos_act = raw_act[:37]
    a_kp = raw_act[37:49]
    a_kd = raw_act[49:61]

    q_ref_isaac = np.clip(q_def_isaac + 0.5 * pos_act, soft_lo, soft_hi)
    kp_tgt = np.clip(
        base_kp_isaac[lower_ids] + 0.5 * a_kp,
        0.5 * base_kp_isaac[lower_ids],
        1.5 * base_kp_isaac[lower_ids],
    )
    kd_tgt = np.clip(
        base_kd_isaac[lower_ids] + 0.5 * a_kd,
        0.5 * base_kd_isaac[lower_ids],
        1.5 * base_kd_isaac[lower_ids],
    )
    kp_new = np.clip(kp_tgt, kp_lower - 1.0, kp_lower + 1.0)
    kd_new = np.clip(kd_tgt, kd_lower - 0.1, kd_lower + 0.1)

    executed_action = np.zeros(61, dtype=np.float64)
    executed_action[:37] = (q_ref_isaac - q_def_isaac) / 0.5
    executed_action[37:49] = (kp_new - base_kp_isaac[lower_ids]) / 0.5
    executed_action[49:61] = (kd_new - base_kd_isaac[lower_ids]) / 0.5

    for i_isaac, i_mj in enumerate(isaac_to_mj):
        data.ctrl[int(i_mj)] = q_ref_isaac[i_isaac]
    for k_loc, i_isaac in enumerate(lower_ids):
        i_mj = int(isaac_to_mj[int(i_isaac)])
        model.actuator_gainprm[i_mj, 0] = kp_new[k_loc]
        model.actuator_biasprm[i_mj, 1] = -kp_new[k_loc]
        model.actuator_biasprm[i_mj, 2] = -kd_new[k_loc]

    return q_ref_isaac, kp_new, kd_new, executed_action


def _read_foot_state_world(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    left_bid: int,
    right_bid: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read (foot_pos_w, foot_quat_wxyz, foot_com_pos_w, foot_lin_vel_w, foot_ang_vel_w) for [L, R]."""
    pos_w = np.stack([data.xpos[left_bid], data.xpos[right_bid]], axis=0).astype(np.float64)
    quat_w = np.stack([data.xquat[left_bid], data.xquat[right_bid]], axis=0).astype(np.float64)
    com_w = np.stack([data.xipos[left_bid], data.xipos[right_bid]], axis=0).astype(np.float64)
    lin_v = np.zeros((2, 3), dtype=np.float64)
    ang_v = np.zeros((2, 3), dtype=np.float64)
    vel6 = np.zeros(6, dtype=np.float64)
    for idx, bid in enumerate((left_bid, right_bid)):
        # flg_local=0 returns [omega_world(3), v_com_world(3)] at body COM xipos
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, vel6, 0)
        ang_v[idx] = vel6[:3]
        lin_v[idx] = vel6[3:6]
    return pos_w, quat_w, com_w, lin_v, ang_v


def run_d0_single(
    dt_ms: float,
    xml_path: Path = DEFAULT_XML_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    control_npz_path: Path = DEFAULT_M3_CONTROL_NPZ,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """D0: 20 ms no-mud, no-ground fixed first-action run (pure physics/PD dt check + gravity impulse)."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    c = np.load(control_npz_path, allow_pickle=False)
    m3_init = {
        "init_root_pos_w": np.asarray(c["init_root_pos_w"][0], dtype=np.float64),
        "init_root_quat_wxyz": np.asarray(c["init_root_quat_wxyz"][0], dtype=np.float64),
        "init_joint_pos": np.asarray(c["init_joint_pos"][0], dtype=np.float64),
        "init_joint_vel": np.asarray(c["init_joint_vel"][0], dtype=np.float64),
    }
    act0 = np.asarray(c["action"][0, 0], dtype=np.float64)

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    dt_s = dt_ms * 1e-3
    decim = int(round(CONTROL_DT_S / dt_s))
    if abs(decim * dt_s - CONTROL_DT_S) > 1e-12:
        raise ValueError(f"dt_s={dt_s} does not evenly divide 20 ms")
    model.opt.timestep = dt_s

    isaac_to_mj = np.asarray(meta["isaac_to_mj"], dtype=np.int64)
    lower_ids = np.asarray(meta["lower_limb_gain_ids_isaac"], dtype=np.int64)
    q_def_isaac = np.asarray(meta["default_joint_pos_isaac"], dtype=np.float64)
    base_kp_isaac = np.asarray(meta["base_kp_isaac"], dtype=np.float64)
    base_kd_isaac = np.asarray(meta["base_kd_isaac"], dtype=np.float64)
    soft_lo = np.asarray(meta["soft_joint_pos_low_isaac"], dtype=np.float64)
    soft_hi = np.asarray(meta["soft_joint_pos_high_isaac"], dtype=np.float64)

    left_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    right_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    total_mass = float(np.sum(model.body_mass))
    g_z = float(model.opt.gravity[2])  # negative (-9.81)

    _reset_to_m3_init(model, data, meta, m3_init)
    v_com_0 = data.subtree_linvel[pelvis_bid].copy()

    kp_lower = base_kp_isaac[lower_ids].copy()
    kd_lower = base_kd_isaac[lower_ids].copy()
    _apply_g1_action_to_mujoco(
        act0, kp_lower, kd_lower, q_def_isaac, base_kp_isaac, base_kd_isaac,
        soft_lo, soft_hi, lower_ids, isaac_to_mj, model, data,
    )

    t_end = np.zeros(decim, dtype=np.float64)
    root_pos_w = np.zeros((decim, 3), dtype=np.float64)
    foot_pos_w = np.zeros((decim, 2, 3), dtype=np.float64)
    foot_vel_w = np.zeros((decim, 2, 3), dtype=np.float64)
    com_vel_w = np.zeros((decim, 3), dtype=np.float64)
    max_ncon = 0

    for k in range(decim):
        data.xfrc_applied[:] = 0.0
        mujoco.mj_step(model, data)
        max_ncon = max(max_ncon, int(data.ncon))
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        mujoco.mj_subtreeVel(model, data)

        fp, _, _, flv, _ = _read_foot_state_world(model, data, left_bid, right_bid)
        t_end[k] = (k + 1) * dt_s
        root_pos_w[k] = data.qpos[:3]
        foot_pos_w[k] = fp
        foot_vel_w[k] = flv
        com_vel_w[k] = data.subtree_linvel[pelvis_bid]

    v_com_end = com_vel_w[-1]
    grav_imp_expected = total_mass * g_z * CONTROL_DT_S
    com_mom_change_z = total_mass * float(v_com_end[2] - v_com_0[2])
    closure_err_Ns = abs(com_mom_change_z - grav_imp_expected)

    summary = {
        "mode": "D0_nomud_20ms",
        "dt_ms": dt_ms,
        "dt_s": dt_s,
        "n_substeps": decim,
        "is_finite": bool(np.all(np.isfinite(foot_pos_w)) and np.all(np.isfinite(com_vel_w))),
        "max_ncon": max_ncon,
        "left_foot_z_end_m": float(foot_pos_w[-1, 0, 2]),
        "right_foot_z_end_m": float(foot_pos_w[-1, 1, 2]),
        "left_foot_vz_end_mps": float(foot_vel_w[-1, 0, 2]),
        "right_foot_vz_end_mps": float(foot_vel_w[-1, 1, 2]),
        "pelvis_z_end_m": float(root_pos_w[-1, 2]),
        "com_vz_0_mps": float(v_com_0[2]),
        "com_vz_end_mps": float(v_com_end[2]),
        "gravity_impulse_expected_Ns": grav_imp_expected,
        "com_mom_change_z_Ns": com_mom_change_z,
        "gravity_impulse_closure_err_Ns": closure_err_Ns,
    }
    traces = {
        "t_end_s": t_end,
        "root_pos_w": root_pos_w,
        "foot_link_pos_w": foot_pos_w,
        "foot_com_lin_vel_w": foot_vel_w,
        "com_vel_w": com_vel_w,
    }
    return sanitize_json_value(summary), traces


@dataclass
class DRunMetrics:
    mode: str  # "D1_fixed_action_mud" or "D2_closed_loop_mud"
    dt_ms: float
    dt_s: float
    duration_s: float
    n_control_steps: int
    n_substeps: int
    is_finite: bool
    diverged: bool
    anomaly_flags: List[str] = field(default_factory=list)
    max_ncon: int = 0
    first_contact_ms: Optional[float] = None
    first_20ms_max_mud_force_N: float = 0.0
    max_sinkage_mm: float = float("nan")
    peak_force_N: float = float("nan")
    min_force_N: float = float("nan")
    net_impulse_Ns: float = float("nan")
    neg_impulse_Ns: float = float("nan")
    final_pelvis_z_m: float = float("nan")
    last_0p2s_F_std_N: float = float("nan")
    end_0p4s_left_depth_mm: float = float("nan")
    end_0p4s_left_link_contrib_mm: float = float("nan")
    end_0p4s_left_orient_contrib_mm: float = float("nan")
    end_0p4s_right_depth_mm: float = float("nan")
    end_0p4s_right_link_contrib_mm: float = float("nan")
    end_0p4s_right_orient_contrib_mm: float = float("nan")
    step0_action_err_vs_m3: float = 0.0
    step0_obs_err_vs_m3: float = 0.0

    def is_valid(self) -> bool:
        return self.is_finite and (not self.diverged) and (len(self.anomaly_flags) == 0)

    def to_dict(self) -> Dict[str, Any]:
        return sanitize_json_value(asdict(self))


def _geom_endpoint_decomp_mm(foot_pos_w: np.ndarray, foot_quat_wxyz: np.ndarray, sole: G1SoleGeometry) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 4x2 geometric depth = (-z_link) + (-min_patch_rel_z) in mm for [L, R] feet."""
    xs = np.linspace(sole.x_min, sole.x_max, 5, dtype=np.float64)
    ys = np.linspace(-sole.y_half, sole.y_half, 3, dtype=np.float64)
    pts = np.array([[u, v, sole.z_sole] for u in 0.5 * (xs[1:] + xs[:-1]) for v in 0.5 * (ys[1:] + ys[:-1])], dtype=np.float64)
    R = quat_wxyz_to_rotmat(torch.from_numpy(foot_quat_wxyz)).numpy()  # (2, 3, 3)
    rel_z = R[:, 2, :] @ pts.T  # (2, 8)
    link_contrib_mm = -foot_pos_w[:, 2] * 1000.0
    orient_contrib_mm = -rel_z.min(axis=-1) * 1000.0
    depth_mm = np.maximum(0.0, link_contrib_mm + orient_contrib_mm)
    return depth_mm, link_contrib_mm, orient_contrib_mm


def run_d1_or_d2_single(
    mode: str,
    dt_ms: float,
    n_control_steps: int = 20,
    xml_path: Path = DEFAULT_XML_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    control_npz_path: Path = DEFAULT_M3_CONTROL_NPZ,
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    actor: Optional[StandaloneDualActor] = None,
) -> Tuple[DRunMetrics, Dict[str, np.ndarray]]:
    """Run D1 (fixed archived actions + raw W25 mud) or D2 (closed-loop CPU policy + raw W25 mud)."""
    if mode not in ("D1_fixed_action_mud", "D2_closed_loop_mud"):
        raise ValueError(f"Unknown mode: {mode!r}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    c = np.load(control_npz_path, allow_pickle=False)
    m3_init = {
        "init_root_pos_w": np.asarray(c["init_root_pos_w"][0], dtype=np.float64),
        "init_root_quat_wxyz": np.asarray(c["init_root_quat_wxyz"][0], dtype=np.float64),
        "init_joint_pos": np.asarray(c["init_joint_pos"][0], dtype=np.float64),
        "init_joint_vel": np.asarray(c["init_joint_vel"][0], dtype=np.float64),
    }
    archived_actions = np.asarray(c["action"][:n_control_steps, 0], dtype=np.float64)
    archived_obs0 = np.asarray(c["obs_policy"][0, 0], dtype=np.float64)
    cmd = np.asarray(c["command"][0, 0], dtype=np.float64)  # [1.0, 0.0, 0.0]

    if mode == "D2_closed_loop_mud" and actor is None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        actor = StandaloneDualActor(ckpt["model_state_dict"])

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    dt_s = dt_ms * 1e-3
    decim = int(round(CONTROL_DT_S / dt_s))
    if abs(decim * dt_s - CONTROL_DT_S) > 1e-12:
        raise ValueError(f"dt_s={dt_s} does not evenly divide 20 ms")
    model.opt.timestep = dt_s
    duration_s = n_control_steps * CONTROL_DT_S
    n_substeps = n_control_steps * decim

    isaac_to_mj = np.asarray(meta["isaac_to_mj"], dtype=np.int64)
    lower_ids = np.asarray(meta["lower_limb_gain_ids_isaac"], dtype=np.int64)
    q_def_isaac = np.asarray(meta["default_joint_pos_isaac"], dtype=np.float64)
    base_kp_isaac = np.asarray(meta["base_kp_isaac"], dtype=np.float64)
    base_kd_isaac = np.asarray(meta["base_kd_isaac"], dtype=np.float64)
    soft_lo = np.asarray(meta["soft_joint_pos_low_isaac"], dtype=np.float64)
    soft_hi = np.asarray(meta["soft_joint_pos_high_isaac"], dtype=np.float64)

    left_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    right_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    sole = G1SoleGeometry()
    mud_cfg = BatchedMudFootConfig(
        params=TABLE_S1_VERTICAL[25],
        assumptions=UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02),
        use_viscous_implicit_06kg=False,  # STRICTLY raw D4-A, NO 0.6 kg approximation!
        tangential_control_enabled=True,
        suction_enabled=True,
        hard_bottom_z_m=None,
    )
    mud_model = BatchedDualFootMudModel(1, mud_cfg, sole=sole, device="cpu", dtype=torch.float64)

    _reset_to_m3_init(model, data, meta, m3_init)
    mud_model.reset()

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

    init_frame = _build_obs_frame()
    step0_obs_err = float(np.max(np.abs(init_frame - archived_obs0)))
    history_buf = np.tile(init_frame[None, :], (5, 1))

    # Control-step buffers (length n_control_steps)
    actions_used = np.zeros((n_control_steps, 61), dtype=np.float64)
    q_ref_hist = np.zeros((n_control_steps, 37), dtype=np.float64)
    kp_hist = np.zeros((n_control_steps, 12), dtype=np.float64)
    kd_hist = np.zeros((n_control_steps, 12), dtype=np.float64)

    # Substep buffers: explicit step-start forces/sinkage vs step-end poses
    t_start_s = np.arange(n_substeps, dtype=np.float64) * dt_s
    t_end_s = (np.arange(n_substeps, dtype=np.float64) + 1.0) * dt_s
    foot_force_w = np.full((n_substeps, 2, 3), np.nan, dtype=np.float64)
    foot_torque_w = np.full((n_substeps, 2, 3), np.nan, dtype=np.float64)
    foot_mud_fz = np.full((n_substeps, 2), np.nan, dtype=np.float64)
    foot_suction_fz = np.full((n_substeps, 2), np.nan, dtype=np.float64)
    foot_max_sinkage_m = np.full((n_substeps, 2), np.nan, dtype=np.float64)
    F_mud_z_total = np.full(n_substeps, np.nan, dtype=np.float64)

    root_pos_w = np.full((n_substeps, 3), np.nan, dtype=np.float64)
    root_quat_wxyz = np.full((n_substeps, 4), np.nan, dtype=np.float64)
    foot_link_pos_w = np.full((n_substeps, 2, 3), np.nan, dtype=np.float64)
    foot_link_quat_wxyz = np.full((n_substeps, 2, 4), np.nan, dtype=np.float64)
    com_vel_w = np.full((n_substeps, 3), np.nan, dtype=np.float64)

    diverged = False
    anomalies: List[str] = []
    max_ncon = 0
    first_contact_ms: Optional[float] = None
    step0_action_err = 0.0
    sub_idx = 0

    with torch.inference_mode():
        for cstep in range(n_control_steps):
            if mode == "D1_fixed_action_mud":
                raw_act = archived_actions[cstep].copy()
            else:
                assert actor is not None
                frame = _build_obs_frame()
                if cstep > 0:
                    history_buf[:-1] = history_buf[1:]
                    history_buf[-1] = frame
                raw_act = actor.act_inference(
                    torch.from_numpy(frame[None, :]).float(),
                    torch.from_numpy(history_buf[None, :, :]).float(),
                )
            if cstep == 0:
                step0_action_err = float(np.max(np.abs(raw_act - archived_actions[0])))

            q_ref_isaac, kp_lower, kd_lower, executed_action = _apply_g1_action_to_mujoco(
                raw_act, kp_lower, kd_lower, q_def_isaac, base_kp_isaac, base_kd_isaac,
                soft_lo, soft_hi, lower_ids, isaac_to_mj, model, data,
            )
            actions_used[cstep] = raw_act
            q_ref_hist[cstep] = q_ref_isaac
            kp_hist[cstep] = kp_lower
            kd_hist[cstep] = kd_lower

            for _ in range(decim):
                # 1. Step-start state (at t_start_s[sub_idx] = sub_idx * dt_s)
                fp0, fq0, fc0, flv0, fav0 = _read_foot_state_world(model, data, left_bid, right_bid)
                out = mud_model.step(
                    torch.from_numpy(fp0[None, :, :]),
                    torch.from_numpy(fq0[None, :, :]),
                    torch.from_numpy(flv0[None, :, :]),
                    torch.from_numpy(fav0[None, :, :]),
                    dt_s,
                    foot_com_pos_w=torch.from_numpy(fc0[None, :, :]),
                )
                F_tot = out.F_total_w[0].numpy()
                tau_tot = out.tau_total_w[0].numpy()
                fz_mud = out.F_mud_z[0].numpy()
                fz_suc = out.F_suction_z[0].numpy()
                d_max = out.max_depth_m[0].numpy()

                if not (np.all(np.isfinite(F_tot)) and np.all(np.isfinite(tau_tot))):
                    diverged = True
                    anomalies.append(f"non_finite_mud_wrench_at_step_{sub_idx}")
                    break

                # 2. Apply wrench ONCE at body COM (xipos) and advance ONE physics step
                data.xfrc_applied[:] = 0.0
                data.xfrc_applied[left_bid, :3] = F_tot[0]
                data.xfrc_applied[left_bid, 3:6] = tau_tot[0]
                data.xfrc_applied[right_bid, :3] = F_tot[1]
                data.xfrc_applied[right_bid, 3:6] = tau_tot[1]
                mujoco.mj_step(model, data)

                max_ncon = max(max_ncon, int(data.ncon))
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                mujoco.mj_comVel(model, data)
                mujoco.mj_subtreeVel(model, data)

                if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                    diverged = True
                    anomalies.append(f"non_finite_mujoco_state_at_step_{sub_idx}")
                    break
                if abs(float(data.qpos[2])) > 5.0 or float(np.max(np.abs(data.qvel))) > 1e4:
                    diverged = True
                    anomalies.append(f"mujoco_blowup_at_step_{sub_idx}(z={data.qpos[2]:.3e},vmax={np.max(np.abs(data.qvel)):.3e})")
                    break

                # 3. Record step-start forces & step-end positions
                foot_force_w[sub_idx] = F_tot
                foot_torque_w[sub_idx] = tau_tot
                foot_mud_fz[sub_idx] = fz_mud
                foot_suction_fz[sub_idx] = fz_suc
                foot_max_sinkage_m[sub_idx] = d_max
                F_mud_z_total[sub_idx] = float(fz_mud[0] + fz_mud[1])

                if first_contact_ms is None and (np.any(d_max > 0.0) or np.any(np.abs(F_tot) > 0.0)):
                    first_contact_ms = float(t_start_s[sub_idx] * 1000.0)

                root_pos_w[sub_idx] = data.qpos[:3]
                root_quat_wxyz[sub_idx] = data.qpos[3:7]
                foot_link_pos_w[sub_idx, 0] = data.xpos[left_bid]
                foot_link_pos_w[sub_idx, 1] = data.xpos[right_bid]
                foot_link_quat_wxyz[sub_idx, 0] = data.xquat[left_bid]
                foot_link_quat_wxyz[sub_idx, 1] = data.xquat[right_bid]
                com_vel_w[sub_idx] = data.subtree_linvel[pelvis_bid]
                sub_idx += 1

            if diverged:
                break

            # Advance MotionPhase after control step
            trans = math.hypot(float(cmd[0]), float(cmd[1]))
            mag = max(trans, abs(float(cmd[2])))
            g_now = _smoothstep((mag - 0.05) / 0.20)
            walk_p = 1.2 - 0.4 * max(0.0, min(1.0, trans / 2.0))
            turn_p = 1.2 + (0.8 - 1.2) * max(0.0, min(1.0, abs(float(cmd[2]))))
            period = walk_p if trans > 0.05 else turn_p
            phase = (phase + CONTROL_DT_S * g_now / period) % 1.0
            gate = max(g_now, max(0.0, gate - CONTROL_DT_S / 0.30))

    if max_ncon > 0:
        anomalies.append(f"unexpected_rigid_contacts(max_ncon={max_ncon})")

    is_finite = bool((not diverged) and sub_idx == n_substeps and np.all(np.isfinite(F_mud_z_total)) and np.all(np.isfinite(root_pos_w)))
    if not is_finite and not anomalies:
        anomalies.append("incomplete_or_non_finite_run")

    if is_finite:
        n_tail = int(round(0.20 / dt_s))
        last_0p2s_std = float(np.std(F_mud_z_total[-n_tail:]))
        first_20ms_max_F = float(np.max(np.abs(F_mud_z_total[:decim])))
        max_sink_mm = float(np.max(foot_max_sinkage_m) * 1000.0)
        peak_F = float(np.max(F_mud_z_total))
        min_F = float(np.min(F_mud_z_total))
        net_imp = float(np.sum(F_mud_z_total) * dt_s)
        neg_imp = float(np.sum(np.minimum(F_mud_z_total, 0.0)) * dt_s)
        final_pz = float(root_pos_w[-1, 2])
        end_d, end_link, end_orient = _geom_endpoint_decomp_mm(foot_link_pos_w[-1], foot_link_quat_wxyz[-1], sole)
    else:
        last_0p2s_std = float("nan")
        first_20ms_max_F = float("nan")
        max_sink_mm = float("nan")
        peak_F = float("nan")
        min_F = float("nan")
        net_imp = float("nan")
        neg_imp = float("nan")
        final_pz = float("nan")
        end_d = np.array([np.nan, np.nan])
        end_link = np.array([np.nan, np.nan])
        end_orient = np.array([np.nan, np.nan])

    metrics = DRunMetrics(
        mode=mode,
        dt_ms=dt_ms,
        dt_s=dt_s,
        duration_s=duration_s,
        n_control_steps=n_control_steps,
        n_substeps=n_substeps,
        is_finite=is_finite,
        diverged=diverged,
        anomaly_flags=anomalies,
        max_ncon=max_ncon,
        first_contact_ms=first_contact_ms,
        first_20ms_max_mud_force_N=first_20ms_max_F,
        max_sinkage_mm=max_sink_mm,
        peak_force_N=peak_F,
        min_force_N=min_F,
        net_impulse_Ns=net_imp,
        neg_impulse_Ns=neg_imp,
        final_pelvis_z_m=final_pz,
        last_0p2s_F_std_N=last_0p2s_std,
        end_0p4s_left_depth_mm=float(end_d[0]),
        end_0p4s_left_link_contrib_mm=float(end_link[0]),
        end_0p4s_left_orient_contrib_mm=float(end_orient[0]),
        end_0p4s_right_depth_mm=float(end_d[1]),
        end_0p4s_right_link_contrib_mm=float(end_link[1]),
        end_0p4s_right_orient_contrib_mm=float(end_orient[1]),
        step0_action_err_vs_m3=step0_action_err,
        step0_obs_err_vs_m3=step0_obs_err,
    )
    traces = {
        "t_start_s": t_start_s,
        "t_end_s": t_end_s,
        "foot_force_w": foot_force_w,
        "foot_torque_w": foot_torque_w,
        "foot_mud_fz_N": foot_mud_fz,
        "foot_suction_fz_N": foot_suction_fz,
        "foot_max_sinkage_m": foot_max_sinkage_m,
        "F_mud_z_total_N": F_mud_z_total,
        "root_pos_w": root_pos_w,
        "root_quat_wxyz": root_quat_wxyz,
        "foot_link_pos_w": foot_link_pos_w,
        "foot_link_quat_wxyz": foot_link_quat_wxyz,
        "com_vel_w": com_vel_w,
        "actions_used": actions_used,
        "q_ref_isaac": q_ref_hist,
        "kp_lower": kp_hist,
        "kd_lower": kd_hist,
    }
    return metrics, traces


def evaluate_d_m3_gates(metrics_list: Sequence[DRunMetrics], gates: Dict[str, float] = D_M3_GATES) -> List[Dict[str, Any]]:
    """Evaluate 5 M3 screening criteria against BOTH h/2 and h/4; std reported separately as dynamic diagnostic."""
    ordered = sorted(metrics_list, key=lambda m: m.dt_ms, reverse=True)
    n = len(ordered)
    out: List[Dict[str, Any]] = []

    def _pair(cand: DRunMetrics, ref: DRunMetrics, exp_ratio: float) -> Dict[str, Any]:
        ratio = cand.dt_ms / ref.dt_ms if ref.dt_ms > 0 else float("inf")
        if abs(ratio - exp_ratio) > gates["halving_ratio_tol"]:
            return {"ref_dt_ms": ref.dt_ms, "valid_pair": False, "reject_reason": f"step_ratio_mismatch({ratio:.6f})", "pass_4gates_no_std": False, "pass_5gates_with_std": False}
        if not cand.is_valid() or not ref.is_valid():
            return {"ref_dt_ms": ref.dt_ms, "valid_pair": False, "reject_reason": "invalid_candidate_or_ref", "pass_4gates_no_std": False, "pass_5gates_with_std": False}
        sink_diff = abs(cand.max_sinkage_mm - ref.max_sinkage_mm)
        net_rel = abs(cand.net_impulse_Ns - ref.net_impulse_Ns) / max(abs(ref.net_impulse_Ns), 1e-12)
        peak_rel = abs(cand.peak_force_N - ref.peak_force_N) / max(abs(ref.peak_force_N), 1e-12)
        pelvis_diff_mm = abs(cand.final_pelvis_z_m - ref.final_pelvis_z_m) * 1000.0
        std_ok = (cand.last_0p2s_F_std_N <= gates["max_last_0p2s_std_N"]) and (ref.last_0p2s_F_std_N <= gates["max_last_0p2s_std_N"])

        # Common 0.400s geometric endpoint decomposition (deepest foot at ref)
        if ref.end_0p4s_left_depth_mm >= ref.end_0p4s_right_depth_mm:
            deep_foot = "left"
            link_diff = ref.end_0p4s_left_link_contrib_mm - cand.end_0p4s_left_link_contrib_mm
            orient_diff = ref.end_0p4s_left_orient_contrib_mm - cand.end_0p4s_left_orient_contrib_mm
            depth_diff = ref.end_0p4s_left_depth_mm - cand.end_0p4s_left_depth_mm
        else:
            deep_foot = "right"
            link_diff = ref.end_0p4s_right_link_contrib_mm - cand.end_0p4s_right_link_contrib_mm
            orient_diff = ref.end_0p4s_right_orient_contrib_mm - cand.end_0p4s_right_orient_contrib_mm
            depth_diff = ref.end_0p4s_right_depth_mm - cand.end_0p4s_right_depth_mm

        p4 = (
            sink_diff <= gates["max_sinkage_diff_mm"]
            and net_rel <= gates["max_net_impulse_rel_diff"]
            and peak_rel <= gates["max_peak_force_rel_diff"]
            and pelvis_diff_mm <= gates["max_final_pelvis_z_diff_mm"]
        )
        return {
            "ref_dt_ms": ref.dt_ms,
            "valid_pair": True,
            "reject_reason": None,
            "max_sinkage_diff_mm": sink_diff,
            "net_impulse_rel_diff": net_rel,
            "peak_force_rel_diff": peak_rel,
            "final_pelvis_z_diff_mm": pelvis_diff_mm,
            "cand_last_0p2s_F_std_N": cand.last_0p2s_F_std_N,
            "ref_last_0p2s_F_std_N": ref.last_0p2s_F_std_N,
            "std_diag_pass_40N": std_ok,
            "pass_4gates_no_std": p4,
            "pass_5gates_with_std": p4 and std_ok,
            "end_0p4s_deep_foot": deep_foot,
            "end_0p4s_link_height_diff_mm": link_diff,
            "end_0p4s_orient_diff_mm": orient_diff,
            "end_0p4s_same_time_depth_diff_mm": depth_diff,
        }

    for i, cand in enumerate(ordered):
        if i + 2 >= n:
            out.append(
                sanitize_json_value(
                    {
                        "mode": cand.mode,
                        "dt_ms": cand.dt_ms,
                        "candidate_valid": cand.is_valid(),
                        "has_both_refs": False,
                        "pass_4gates_both_refs": False,
                        "pass_5gates_both_refs": False,
                        "vs_half": None,
                        "vs_quarter": None,
                    }
                )
            )
            continue
        r2, r4 = ordered[i + 1], ordered[i + 2]
        mid_ok = abs(r2.dt_ms / r4.dt_ms - 2.0) <= gates["halving_ratio_tol"]
        p2 = _pair(cand, r2, 2.0)
        p4 = _pair(cand, r4, 4.0)
        out.append(
            sanitize_json_value(
                {
                    "mode": cand.mode,
                    "dt_ms": cand.dt_ms,
                    "candidate_valid": cand.is_valid(),
                    "has_both_refs": True,
                    "pass_4gates_both_refs": bool(mid_ok and cand.is_valid() and p2["pass_4gates_no_std"] and p4["pass_4gates_no_std"]),
                    "pass_5gates_both_refs": bool(mid_ok and cand.is_valid() and p2["pass_5gates_with_std"] and p4["pass_5gates_with_std"]),
                    "vs_half": p2,
                    "vs_quarter": p4,
                }
            )
        )
    return out
