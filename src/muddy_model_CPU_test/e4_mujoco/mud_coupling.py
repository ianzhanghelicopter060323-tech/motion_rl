"""E4 whole-body G1 dual-foot zoned mud coupling in MuJoCo CPU (Plan §5).

Key physics guarantees:
  - Rigid ground plane collision DISABLED (contype=0, conaffinity=0); ZERO hidden rigid support under feet.
  - Each foot sole (official ankle_roll_link/Cube: x in [-0.06563756, +0.13747166], y in [-0.03273462, +0.03273462],
    z = -0.034424 m) is discretized into an nx x ny patch grid (default 4 x 2 = 8 patches/foot).
  - Normal channel per patch: exact D4-A ScalarMudChannel with per-foot independent parameters & suction_enabled switch.
  - Tangential channel per patch: explicitly tagged [Bounded Tangential Engineering Control] (NOT unverified 3D Chen 2026).
  - Hard-bottom: OFF by default for free mud; optional explicit hard_bottom_z_m control strictly flagged & logged separately.
  - Applied to MuJoCo body COM via data.xfrc_applied[foot_bid] = [sum F_i, sum (r_i - xipos) x F_i].
  - Full-state snapshot (MuJoCo qpos/qvel/ctrl/gains + policy phase/gate/history/executed + all mud patch states)
    for bit-exact deterministic replay and controlled counterfactual perturbations.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
PARENT_DIR = THIS_DIR.parent
for p in (str(THIS_DIR), str(PARENT_DIR), str(PARENT_DIR / "e3b_bearing")):
    if p not in sys.path:
        sys.path.insert(0, p)

from core import ChannelState, ScalarMudChannel
from load_extractor import G1SoleGeometry
from params import MudConstitutiveParams, TABLE_S1_VERTICAL, UnresolvedAssumptions
from policy_replay import StandaloneDualActor, _quat_wxyz_to_rotmat, _smoothstep


def build_mud_mjcf_no_rigid_ground(rigid_xml_path: Path, mud_xml_out: Path) -> Path:
    """Create a MuJoCo MJCF identical to rigid G1 except ground plane collision is DISABLED."""
    tree = ET.parse(rigid_xml_path)
    root = tree.getroot()
    for geom in root.iter("geom"):
        if geom.attrib.get("name") == "ground":
            geom.attrib["contype"] = "0"
            geom.attrib["conaffinity"] = "0"
    mud_xml_out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(mud_xml_out, encoding="utf-8")
    return mud_xml_out


@dataclass
class MudFootConfig:
    params: MudConstitutiveParams
    assumptions: UnresolvedAssumptions = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)
    suction_enabled: bool = True
    tangential_control_enabled: bool = True
    mu_tan: float = 0.70            # [Bounded Tangential Engineering Control] Coulomb-like cap
    c_tan_Pa_s_per_m: float = 6000.0  # [Bounded Tangential Engineering Control] viscous drag
    v_tan_eps: float = 0.02
    hard_bottom_z_m: Optional[float] = None
    hard_k_N_per_m: float = 2.0e5
    hard_c_Ns_per_m: float = 2.0e3


class ZonedMudFoot:
    """Discretized sole patch array applying D4-A normal + bounded tangential engineering control."""

    def __init__(
        self,
        cfg: MudFootConfig,
        sole: G1SoleGeometry = G1SoleGeometry(),
        nx: int = 4,
        ny: int = 2,
        mud_surface_z: float = 0.0,
    ):
        self.cfg = cfg
        self.sole = sole
        self.nx = nx
        self.ny = ny
        self.mud_surface_z = mud_surface_z

        xs = np.linspace(sole.x_min, sole.x_max, nx + 1)
        ys = np.linspace(-sole.y_half, sole.y_half, ny + 1)
        xc = 0.5 * (xs[:-1] + xs[1:])
        yc = 0.5 * (ys[:-1] + ys[1:])
        XX, YY = np.meshgrid(xc, yc, indexing="ij")
        self.pts_local = np.stack([XX.ravel(), YY.ravel(), np.full(nx * ny, sole.z_sole)], axis=-1)
        self.n_patches = nx * ny
        self.patch_area = sole.flat_area / self.n_patches

        self.channels = [
            ScalarMudChannel(cfg.params, cfg.assumptions, sigma_Y_mode="table")
            for _ in range(self.n_patches)
        ]
        self.prev_d = np.zeros(self.n_patches, dtype=np.float64)
        self.prev_u = np.zeros(self.n_patches, dtype=np.float64)

    def set_config(self, new_cfg: MudFootConfig, preserve_states: bool = True) -> None:
        """Swap foot mud parameters (e.g. counterfactual front strength or rear suction switch)."""
        saved = [copy.deepcopy(ch.state) for ch in self.channels] if preserve_states else None
        self.cfg = new_cfg
        self.channels = [
            ScalarMudChannel(new_cfg.params, new_cfg.assumptions, sigma_Y_mode="table")
            for _ in range(self.n_patches)
        ]
        if saved is not None:
            for ch, st in zip(self.channels, saved):
                ch.state = st
                if not new_cfg.suction_enabled:
                    ch.state.s = 0.0
                    ch.state.suction_active = False

    def get_snapshot(self) -> Dict[str, Any]:
        return {
            "states": [copy.deepcopy(ch.state) for ch in self.channels],
            "prev_d": self.prev_d.copy(),
            "prev_u": self.prev_u.copy(),
        }

    def restore_snapshot(self, snap: Dict[str, Any]) -> None:
        for ch, st in zip(self.channels, snap["states"]):
            ch.state = copy.deepcopy(st)
            if not self.cfg.suction_enabled:
                ch.state.s = 0.0
                ch.state.suction_active = False
        self.prev_d = snap["prev_d"].copy()
        self.prev_u = snap["prev_u"].copy()

    def compute_wrench(
        self,
        body_xpos: np.ndarray,
        body_xmat: np.ndarray,
        body_xipos: np.ndarray,
        body_linvel_w: np.ndarray,
        body_angvel_w: np.ndarray,
        dt: float,
    ) -> Dict[str, Any]:
        """Compute total world force & torque about xipos over all sole patches."""
        R = body_xmat.reshape(3, 3)
        F_mud_tot = np.zeros(3, dtype=np.float64)
        F_hb_tot = np.zeros(3, dtype=np.float64)
        F_tan_tot = np.zeros(3, dtype=np.float64)
        tau_tot = np.zeros(3, dtype=np.float64)
        max_depth = 0.0
        n_submerged = 0
        hb_hit = False
        suction_z_sum = 0.0

        for i in range(self.n_patches):
            r_w = body_xpos + R @ self.pts_local[i]
            # Exact velocity of patch point r_w using body COM velocity & angular velocity
            v_w = body_linvel_w + np.cross(body_angvel_w, r_w - body_xipos)
            d1 = max(0.0, self.mud_surface_z - float(r_w[2]))
            u1 = -float(v_w[2])  # downward positive

            if d1 > max_depth:
                max_depth = d1
            if d1 > 0.0:
                n_submerged += 1

            ch = self.channels[i]
            out, _ = ch.step(
                float(self.prev_d[i]), float(self.prev_u[i]), d1, u1, dt,
                d_mid=0.5 * (float(self.prev_d[i]) + d1),
                u_mid=0.5 * (float(self.prev_u[i]) + u1),
                release_on_zero=True,
            )
            self.prev_d[i] = d1
            self.prev_u[i] = u1

            # Normal stress (ZERO in air! Implicit-Euler stabilization on stiff linear dashpot eta_inf*u/Lc)
            if not out.in_contact or d1 <= 0.0:
                fz_mud = 0.0
                sig_s = 0.0
            else:
                sig_s = out.sigma_s_gated if self.cfg.suction_enabled else 0.0
                if not self.cfg.suction_enabled:
                    ch.state.s = 0.0
                    ch.state.suction_active = False
                c_patch = self.patch_area * self.cfg.params.eta_inf / self.cfg.assumptions.Lc
                # Effective ankle vertical/rotational mass share per patch (~0.6 kg ankle link)
                m_patch_eff = 0.6 / self.n_patches
                u_visc_imp = u1 / (1.0 + dt * c_patch / max(m_patch_eff, 1e-4))
                sig_visc = self.cfg.params.eta_inf * (u_visc_imp / self.cfg.assumptions.Lc)
                sig_n = out.sigma_b + ch.state.q + sig_visc + sig_s
                fz_mud = self.patch_area * sig_n
            suction_z_sum += self.patch_area * sig_s

            # Optional hard-bottom control (strictly flagged & separated)
            fz_hb = 0.0
            if self.cfg.hard_bottom_z_m is not None and d1 > self.cfg.hard_bottom_z_m:
                hb_hit = True
                pen = d1 - self.cfg.hard_bottom_z_m
                fz_hb = (self.cfg.hard_k_N_per_m / self.n_patches) * pen + (self.cfg.hard_c_Ns_per_m / self.n_patches) * max(0.0, u1)

            # Bounded tangential engineering control (explicitly NOT Chen 2026 unverified 3D horizontal)
            f_xy = np.zeros(2, dtype=np.float64)
            if self.cfg.tangential_control_enabled and d1 > 0.0:
                v_xy = v_w[:2]
                v_norm = float(np.linalg.norm(v_xy))
                if v_norm > 1e-9:
                    fn_pos = max(0.0, fz_mud + fz_hb)
                    f_coul = self.cfg.mu_tan * fn_pos
                    f_visc = self.cfg.c_tan_Pa_s_per_m * self.patch_area * min(1.0, d1 / self.cfg.assumptions.Lc) * v_norm
                    f_mag = min(f_coul + f_visc, 1.5 * max(fn_pos, 50.0))
                    f_xy = -f_mag * (v_xy / (v_norm + self.cfg.v_tan_eps))

            f_patch = np.array([f_xy[0], f_xy[1], fz_mud + fz_hb], dtype=np.float64)
            F_mud_tot[2] += fz_mud
            F_hb_tot[2] += fz_hb
            F_tan_tot[:2] += f_xy
            tau_tot += np.cross(r_w - body_xipos, f_patch)

        F_total = np.array([F_tan_tot[0], F_tan_tot[1], F_mud_tot[2] + F_hb_tot[2]], dtype=np.float64)
        return {
            "F_total_w": F_total,
            "tau_total_w": tau_tot,
            "F_mud_z": float(F_mud_tot[2]),
            "F_hb_z": float(F_hb_tot[2]),
            "F_suction_z": float(suction_z_sum),
            "F_tan_xy": F_tan_tot[:2].copy(),
            "max_depth_m": float(max_depth),
            "submerged_area_m2": float(n_submerged * self.patch_area),
            "hard_bottom_hit": hb_hit,
        }


class G1MudSimulator:
    """Whole-body G1 MuJoCo CPU simulator with zoned mud feet, real DualActorCritic policy, and exact snapshots."""

    def __init__(
        self,
        mud_xml_path: Path,
        meta_path: Path,
        ckpt_path: Path,
        left_cfg: MudFootConfig,
        right_cfg: MudFootConfig,
        physics_dt_s: float = 0.005,
        step_dt_s: float = 0.02,
        phase_mode: str = "adaptive",
        turn_period_s: Tuple[float, float] = (1.2, 0.8),
        knee_ankle_gain_scale: float = 1.0,
    ):
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.actor = StandaloneDualActor(ckpt["model_state_dict"])

        self.model = mujoco.MjModel.from_xml_path(str(mud_xml_path))
        self.data = mujoco.MjData(self.model)
        self.dt = float(physics_dt_s)
        self.step_dt = float(step_dt_s)
        self.decimation = max(1, int(round(self.step_dt / self.dt)))
        self.model.opt.timestep = self.dt

        self.phase_mode = phase_mode
        self.turn_period_s = turn_period_s
        self.knee_ankle_gain_scale = float(knee_ankle_gain_scale)

        self.isaac_to_mj = np.array(self.meta["isaac_to_mj"], dtype=np.int64)
        self.lower_ids = np.array(self.meta["lower_limb_gain_ids_isaac"], dtype=np.int64)
        self.q_def_isaac = np.array(self.meta["default_joint_pos_isaac"], dtype=np.float64)
        self.base_kp_isaac = np.array(self.meta["base_kp_isaac"], dtype=np.float64)
        self.base_kd_isaac = np.array(self.meta["base_kd_isaac"], dtype=np.float64)
        self.soft_lo = np.array(self.meta["soft_joint_pos_low_isaac"], dtype=np.float64)
        self.soft_hi = np.array(self.meta["soft_joint_pos_high_isaac"], dtype=np.float64)

        # Indices inside lower_ids (12 joints) that are knee or ankle (for gain perturbation)
        isaac_names = self.meta["isaac_joint_order"]
        self.knee_ankle_lower_mask = np.array([
            ("knee" in isaac_names[i] or "ankle" in isaac_names[i]) for i in self.lower_ids
        ], dtype=bool)

        self.left_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.right_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.pelvis_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.total_mass = float(np.sum(self.model.body_mass))
        self.g_val = abs(float(self.model.opt.gravity[2]))

        self.left_foot = ZonedMudFoot(left_cfg)
        self.right_foot = ZonedMudFoot(right_cfg)

        self.reset()

    def reset(self, init_root_z: Optional[float] = None) -> None:
        mujoco.mj_resetData(self.model, self.data)
        pos0 = list(self.meta["init_root_pos"])
        if init_root_z is not None:
            pos0[2] = float(init_root_z)
        self.data.qpos[:3] = pos0
        self.data.qpos[3:7] = self.meta["init_root_quat_wxyz"]
        for i_isaac, i_mj in enumerate(self.isaac_to_mj):
            self.data.qpos[7 + i_mj] = self.q_def_isaac[i_isaac]
            self.data.ctrl[i_mj] = self.q_def_isaac[i_isaac]
        self.data.qvel[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_subtreeVel(self.model, self.data)

        self.kp_lower = self.base_kp_isaac[self.lower_ids].copy()
        self.kd_lower = self.base_kd_isaac[self.lower_ids].copy()
        self.q_ref_isaac = self.q_def_isaac.copy()
        self.executed_action = np.zeros(37 + 24, dtype=np.float64)
        self.phase = 0.0
        self.gate = 0.0
        self.step_count = 0
        self.sim_time_s = 0.0
        self.left_foot = ZonedMudFoot(self.left_foot.cfg)
        self.right_foot = ZonedMudFoot(self.right_foot.cfg)
        self._apply_actuator_gains()

        init_frame = self._build_obs_frame(np.zeros(3))
        self.history_buf = np.tile(init_frame[None, :], (self.actor.history_len, 1))

    def _apply_actuator_gains(self) -> None:
        for k_loc, i_isaac in enumerate(self.lower_ids):
            i_mj = int(self.isaac_to_mj[i_isaac])
            mult = self.knee_ankle_gain_scale if self.knee_ankle_lower_mask[k_loc] else 1.0
            kp = self.kp_lower[k_loc] * mult
            kd = self.kd_lower[k_loc] * mult
            self.model.actuator_gainprm[i_mj, 0] = kp
            self.model.actuator_biasprm[i_mj, 1] = -kp
            self.model.actuator_biasprm[i_mj, 2] = -kd

    def _build_obs_frame(self, cmd: np.ndarray) -> np.ndarray:
        R_root = _quat_wxyz_to_rotmat(self.data.qpos[3:7])
        ang_vel_b = self.data.qvel[3:6].copy()
        proj_grav = R_root.T @ np.array([0.0, 0.0, -1.0])
        q_rel = self.data.qpos[7:][self.isaac_to_mj] - self.q_def_isaac
        dq = self.data.qvel[6:][self.isaac_to_mj]
        ang = math.tau * self.phase
        phase_obs = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)
        return np.concatenate([ang_vel_b, proj_grav, cmd, q_rel, dq, self.executed_action, phase_obs])

    def save_snapshot(self) -> Dict[str, Any]:
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "ctrl": self.data.ctrl.copy(),
            "kp_lower": self.kp_lower.copy(),
            "kd_lower": self.kd_lower.copy(),
            "q_ref_isaac": self.q_ref_isaac.copy(),
            "executed_action": self.executed_action.copy(),
            "history_buf": self.history_buf.copy(),
            "phase": float(self.phase),
            "gate": float(self.gate),
            "step_count": int(self.step_count),
            "sim_time_s": float(self.sim_time_s),
            "left_foot": self.left_foot.get_snapshot(),
            "right_foot": self.right_foot.get_snapshot(),
        }

    def restore_snapshot(self, snap: Dict[str, Any]) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = snap["qpos"]
        self.data.qvel[:] = snap["qvel"]
        self.data.ctrl[:] = snap["ctrl"]
        self.data.xfrc_applied[:] = 0.0
        self.kp_lower = snap["kp_lower"].copy()
        self.kd_lower = snap["kd_lower"].copy()
        self.q_ref_isaac = snap["q_ref_isaac"].copy()
        self.executed_action = snap["executed_action"].copy()
        self.history_buf = snap["history_buf"].copy()
        self.phase = float(snap["phase"])
        self.gate = float(snap["gate"])
        self.step_count = int(snap["step_count"])
        self.sim_time_s = float(snap["sim_time_s"])
        self.left_foot.restore_snapshot(snap["left_foot"])
        self.right_foot.restore_snapshot(snap["right_foot"])
        self._apply_actuator_gains()
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_subtreeVel(self.model, self.data)

    def step_policy(self, cmd_vx: float, cmd_vy: float = 0.0, cmd_yaw: float = 0.0) -> List[Dict[str, Any]]:
        """Execute one 20 ms policy step (= decimation physics substeps) and return per-substep logs."""
        cmd = np.array([cmd_vx, cmd_vy, cmd_yaw], dtype=np.float64)
        frame = self._build_obs_frame(cmd)
        if self.step_count > 0:
            self.history_buf[:-1] = self.history_buf[1:]
            self.history_buf[-1] = frame
        else:
            self.history_buf[:] = frame[None, :]

        raw_act = self.actor.act_inference(
            torch.from_numpy(frame[None, :]).float(),
            torch.from_numpy(self.history_buf[None, :, :]).float(),
        )
        pos_act = raw_act[:37]
        a_kp = raw_act[37:49]
        a_kd = raw_act[49:61]

        self.q_ref_isaac = np.clip(self.q_def_isaac + 0.5 * pos_act, self.soft_lo, self.soft_hi)
        kp_tgt = np.clip(self.base_kp_isaac[self.lower_ids] + 0.5 * a_kp, 0.5 * self.base_kp_isaac[self.lower_ids], 1.5 * self.base_kp_isaac[self.lower_ids])
        kd_tgt = np.clip(self.base_kd_isaac[self.lower_ids] + 0.5 * a_kd, 0.5 * self.base_kd_isaac[self.lower_ids], 1.5 * self.base_kd_isaac[self.lower_ids])
        self.kp_lower = np.clip(kp_tgt, self.kp_lower - 1.0, self.kp_lower + 1.0)
        self.kd_lower = np.clip(kd_tgt, self.kd_lower - 0.1, self.kd_lower + 0.1)

        self.executed_action[:37] = (self.q_ref_isaac - self.q_def_isaac) / 0.5
        self.executed_action[37:49] = (self.kp_lower - self.base_kp_isaac[self.lower_ids]) / 0.5
        self.executed_action[49:61] = (self.kd_lower - self.base_kd_isaac[self.lower_ids]) / 0.5

        for i_isaac, i_mj in enumerate(self.isaac_to_mj):
            self.data.ctrl[i_mj] = self.q_ref_isaac[i_isaac]
        self._apply_actuator_gains()

        logs: List[Dict[str, Any]] = []
        for _ in range(self.decimation):
            # Ensure cvel / xpos / xmat are up to date before computing mud wrench
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_comVel(self.model, self.data)

            # Exact world-aligned 6D velocity at each foot body's COM (xipos): [ang_w(0:3), lin_w(3:6)]
            vel6_L = np.zeros(6, dtype=np.float64)
            vel6_R = np.zeros(6, dtype=np.float64)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.left_bid, vel6_L, 0)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.right_bid, vel6_R, 0)
            wL = self.left_foot.compute_wrench(
                self.data.xpos[self.left_bid], self.data.xmat[self.left_bid],
                self.data.xipos[self.left_bid], vel6_L[3:6], vel6_L[0:3], self.dt,
            )
            wR = self.right_foot.compute_wrench(
                self.data.xpos[self.right_bid], self.data.xmat[self.right_bid],
                self.data.xipos[self.right_bid], vel6_R[3:6], vel6_R[0:3], self.dt,
            )

            self.data.xfrc_applied[:] = 0.0
            self.data.xfrc_applied[self.left_bid, 0:3] = wL["F_total_w"]
            self.data.xfrc_applied[self.left_bid, 3:6] = wL["tau_total_w"]
            self.data.xfrc_applied[self.right_bid, 0:3] = wR["F_total_w"]
            self.data.xfrc_applied[self.right_bid, 3:6] = wR["tau_total_w"]

            mujoco.mj_step(self.model, self.data)
            self.sim_time_s += self.dt

            # Post-step exact kinematics & COM velocity
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_comVel(self.model, self.data)
            mujoco.mj_subtreeVel(self.model, self.data)
            v_com = self.data.subtree_linvel[self.pelvis_bid].copy()
            R_root = _quat_wxyz_to_rotmat(self.data.qpos[3:7])
            vx_b = float((R_root.T @ self.data.qvel[:3])[0])

            # Check fall (pelvis z < 0.35 m or torso center z < 0.25 m or nonfinite)
            finite_ok = bool(np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
            fell = (not finite_ok) or (float(self.data.qpos[2]) < 0.35) or (float(self.data.xpos[self.torso_bid, 2]) < 0.25)

            logs.append({
                "t_s": self.sim_time_s,
                "root_pos_w": self.data.qpos[:3].copy(),
                "root_quat_wxyz": self.data.qpos[3:7].copy(),
                "vx_b": vx_b,
                "com_vel_w": v_com,
                "F_L_w": wL["F_total_w"].copy(),
                "F_R_w": wR["F_total_w"].copy(),
                "F_L_mud_z": wL["F_mud_z"],
                "F_R_mud_z": wR["F_mud_z"],
                "F_L_hb_z": wL["F_hb_z"],
                "F_R_hb_z": wR["F_hb_z"],
                "F_L_suc_z": wL["F_suction_z"],
                "F_R_suc_z": wR["F_suction_z"],
                "z_sink_L": wL["max_depth_m"],
                "z_sink_R": wR["max_depth_m"],
                "area_L": wL["submerged_area_m2"],
                "area_R": wR["submerged_area_m2"],
                "hb_hit_L": wL["hard_bottom_hit"],
                "hb_hit_R": wR["hard_bottom_hit"],
                "foot_pos_L": self.data.xpos[self.left_bid].copy(),
                "foot_pos_R": self.data.xpos[self.right_bid].copy(),
                "foot_quat_L": self.data.xquat[self.left_bid].copy(),
                "foot_quat_R": self.data.xquat[self.right_bid].copy(),
                "fell": fell,
            })
            if fell:
                break

        # Advance MotionPhase after policy step
        self.step_count += 1
        trans = math.hypot(cmd_vx, cmd_vy)
        mag = max(trans, abs(cmd_yaw))
        g_now = _smoothstep((mag - 0.05) / 0.20)
        if self.phase_mode == "fixed":
            period = 0.8
        else:
            walk_p = 1.2 - 0.4 * max(0.0, min(1.0, trans / 2.0))
            turn_p = self.turn_period_s[0] + (self.turn_period_s[1] - self.turn_period_s[0]) * max(0.0, min(1.0, abs(cmd_yaw)))
            period = walk_p if trans > 0.05 else turn_p
        self.phase = (self.phase + self.step_dt * g_now / period) % 1.0
        self.gate = max(g_now, max(0.0, self.gate - self.step_dt / 0.30))
        return logs
