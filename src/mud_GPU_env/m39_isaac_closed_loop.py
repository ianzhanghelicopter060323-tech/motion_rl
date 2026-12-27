"""M3.9 Part 2B: Real Isaac Lab Single-Env Closed-Loop Evaluation (Rigid, Mud EX, Mud Online WB).

Runs identical initial state, policy (Exp09 model_699.pt), seed=42, 20 ms control period,
speed=1.0 m/s on single-env G1 in Isaac Lab:
  - `rigid`: Rigid ground baseline.
  - `mud_ex`: Groundless W25 mud explicit baseline (`IsaacG1MudAdapter`, `raw_d4a`).
  - `mud_wb_online`: Genuine ONLINE whole-body semi-implicit coupling in Isaac Lab using live
    PhysX `get_generalized_mass_matrices()`, `get_jacobians()`, `get_gravity_compensation_forces()`,
    `get_coriolis_and_centrifugal_compensation_forces()`, and live Picard tangential coupling.
    (NEVER offline replay; logs per-substep `v_pred_err`, `visc_mismatch_N`, `pc_nonconv`,
    and CUDA-synchronized timing breakdown: physics vs mud_solve vs dispatch/sync.)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .batched_d4a import BatchedScalarMudChannel
from .batched_foot import quat_wxyz_to_rotmat
from .closed_loop_core import (
    MudContactSensorProxy,
    compute_foot_center_sinkage,
    compute_mud_feet_slide_penalty,
    partition_m3_fall_body_indices,
)
from .contact_diagnostics import MudContactTimeTracker, NonFootFallDetector
from .isaac_adapter import FOOT_BODY_NAMES, IsaacG1MudAdapter
from .params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL, UnresolvedAssumptions
from .probe_rigid import safe_close_sim_and_app, validate_dt
from .wrench_utils import world_wrench_to_body_frame

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTROL_DT_S = 0.020


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def build_sole_local_points_torch(
    sole: G1SoleGeometry,
    nx: int = 4,
    ny: int = 2,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, float]:
    xs = torch.linspace(
        sole.x_min + 0.5 * (sole.x_max - sole.x_min) / nx,
        sole.x_max - 0.5 * (sole.x_max - sole.x_min) / nx,
        nx,
        device=device,
        dtype=dtype,
    )
    y_min = -sole.y_half
    y_max = sole.y_half
    ys = torch.linspace(
        y_min + 0.5 * (y_max - y_min) / ny,
        y_max - 0.5 * (y_max - y_min) / ny,
        ny,
        device=device,
        dtype=dtype,
    )
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1), torch.full((nx * ny,), sole.z_sole, device=device, dtype=dtype)], dim=-1)
    dA = float((sole.x_max - sole.x_min) * (y_max - y_min) / (nx * ny))
    return pts, dA


def build_patch_vertical_jacobian_torch(
    J_feet_6d: torch.Tensor,   # (2, 6, nv) [lin_w(3), ang_w(3)]
    patch_arms_w: torch.Tensor,  # (2, 8, 3) r_patch - r_com
) -> torch.Tensor:
    """Build exact 16xnv vertical velocity Jacobian J_z for sole patches.

    Since v_p = v_com + omega x r_arm, the z-component is:
        v_{p,z} = v_{com,z} + r_y * omega_x - r_x * omega_y
    Therefore:
        J_{z,p} = J_lin[2] + r_y * J_ang[0] - r_x * J_ang[1].
    """
    rows: List[torch.Tensor] = []
    for fi in range(2):
        J_lin_z = J_feet_6d[fi, 2, :].unsqueeze(0)          # (1, nv)
        J_ang_x = J_feet_6d[fi, 3, :].unsqueeze(0)          # (1, nv)
        J_ang_y = J_feet_6d[fi, 4, :].unsqueeze(0)          # (1, nv)
        rx = patch_arms_w[fi, :, 0].unsqueeze(-1)           # (8, 1)
        ry = patch_arms_w[fi, :, 1].unsqueeze(-1)           # (8, 1)
        Jz_f = J_lin_z + ry * J_ang_x - rx * J_ang_y        # (8, nv)
        rows.append(Jz_f)
    return torch.cat(rows, dim=0)                           # (16, nv)


def compute_tangential_patch_forces_torch(
    v_xy: torch.Tensor,      # (16, 2)
    d_m: torch.Tensor,       # (16,)
    f_n: torch.Tensor,       # (16,)
    dA: float,
    cfg: BatchedMudFootConfig,
) -> torch.Tensor:
    """Pure-PyTorch tangential mud patch force strictly matching `batched_foot.py` lines 211-227."""
    if not cfg.tangential_control_enabled:
        return torch.zeros_like(v_xy)
    v_norm = torch.linalg.norm(v_xy, dim=-1)  # (16,)
    tan_active = (d_m > 0.0) & (v_norm > 1e-9)
    fn_pos = torch.clamp_min(f_n, 0.0)
    f_coul = float(cfg.mu_tan) * fn_pos
    Lc = float(cfg.assumptions.Lc)
    f_visc = float(cfg.c_tan_Pa_s_per_m) * float(dA) * torch.clamp_max(d_m / Lc, 1.0) * v_norm
    cap = 1.5 * torch.clamp_min(fn_pos, 50.0)
    f_mag = torch.minimum(f_coul + f_visc, cap)
    denom = v_norm + float(cfg.v_tan_eps)
    scale = torch.where(tan_active, -f_mag / denom, torch.zeros_like(v_norm))
    return scale.unsqueeze(-1) * v_xy


def assemble_foot_wrenches_torch(
    f_xy: torch.Tensor,        # (16, 2)
    f_z: torch.Tensor,         # (16,)
    patch_arms_w: torch.Tensor,  # (2, 8, 3)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Assemble world-frame (F_w, tau_w about foot COM) for left & right feet, shape (2, 3)."""
    f3 = torch.cat([f_xy, f_z.unsqueeze(-1)], dim=-1).reshape(2, 8, 3)
    F_tot = torch.sum(f3, dim=1)
    tau_tot = torch.sum(torch.linalg.cross(patch_arms_w, f3, dim=-1), dim=1)
    return F_tot, tau_tot


class IsaacOnlineWholeBodyMudCoupler:
    """Genuine online whole-body semi-implicit mud coupler inside Isaac Lab physics substeps."""

    def __init__(
        self,
        robot: Any,
        mud_cfg: BatchedMudFootConfig,
        env_origins: torch.Tensor,
        sole: G1SoleGeometry = G1SoleGeometry(),
        max_pc_iters: int = 10,
        pc_tol_N: float = 1e-4,
        include_kd_in_meff: bool = True,
    ):
        self.robot = robot
        self.cfg = mud_cfg
        self.sole = sole
        self.device = torch.device(robot.device)
        self.env_origins = env_origins.to(device=self.device, dtype=torch.float64)
        self.foot_body_ids = [robot.body_names.index(n) for n in FOOT_BODY_NAMES]
        self._foot_ids_t = torch.tensor(self.foot_body_ids, dtype=torch.long, device=self.device)
        self.max_pc_iters = int(max_pc_iters)
        self.pc_tol_N = float(pc_tol_N)
        self.include_kd_in_meff = bool(include_kd_in_meff)

        self.pts_local, self.dA = build_sole_local_points_torch(sole, nx=4, ny=2, device=self.device, dtype=torch.float64)
        self.c_patch_full = float(self.dA * mud_cfg.params.eta_inf / mud_cfg.assumptions.Lc)
        self.channels = BatchedScalarMudChannel(
            (1, 2, 8), mud_cfg.params, mud_cfg.assumptions, sigma_Y_mode="table", device=self.device, dtype=torch.float64
        )
        self.channels.reset()
        self.prev_d = torch.zeros((1, 2, 8), device=self.device, dtype=torch.float64)
        self.prev_u = torch.zeros((1, 2, 8), device=self.device, dtype=torch.float64)
        self._applied_this_substep = False

        # Last substep prediction cache for post-step actual vs predicted audit
        self._last_pred_v1: Optional[torch.Tensor] = None
        self._last_Jz: Optional[torch.Tensor] = None
        self._last_c_active: Optional[torch.Tensor] = None
        self._last_f_visc: Optional[torch.Tensor] = None
        self._last_any_in_mud: bool = False

    def reset(self, env_ids: Optional[Any] = None) -> None:
        self.channels.reset()
        self.prev_d.zero_()
        self.prev_u.zero_()
        self.clear_wrench()
        self._applied_this_substep = False

    def clear_wrench(self) -> None:
        self.robot._external_force_b[:, self._foot_ids_t] = 0.0
        self.robot._external_torque_b[:, self._foot_ids_t] = 0.0
        has_any = bool(self.robot._external_force_b.any().item() or self.robot._external_torque_b.any().item())
        self.robot.has_external_wrench = has_any

    def notify_sim_stepped(self) -> None:
        self.clear_wrench()
        self._applied_this_substep = False

    def step_and_apply(self, dt: float) -> Dict[str, Any]:
        if self._applied_this_substep:
            raise RuntimeError("Duplicate online WB application in same substep.")

        rdata = self.robot.data
        pv = self.robot.root_physx_view
        origin = self.env_origins[0]  # (3,)

        f_link_pos = rdata.body_link_pos_w[0, self._foot_ids_t].to(torch.float64) - origin[None, :]  # (2, 3)
        f_link_quat = rdata.body_link_quat_w[0, self._foot_ids_t].to(torch.float64)                 # (2, 4)
        f_com_pos = rdata.body_com_pos_w[0, self._foot_ids_t].to(torch.float64) - origin[None, :]   # (2, 3)
        f_lin_vel = rdata.body_com_lin_vel_w[0, self._foot_ids_t].to(torch.float64)                 # (2, 3)
        f_ang_vel = rdata.body_com_ang_vel_w[0, self._foot_ids_t].to(torch.float64)                 # (2, 3)

        R = quat_wxyz_to_rotmat(f_link_quat)  # (2, 3, 3)
        patch_pos_w = f_link_pos[:, None, :] + torch.einsum("fij,pj->fpi", R, self.pts_local)  # (2, 8, 3)
        patch_arms_w = patch_pos_w - f_com_pos[:, None, :]                                     # (2, 8, 3)
        patch_vel_w = f_lin_vel[:, None, :] + torch.linalg.cross(f_ang_vel[:, None, :].expand_as(patch_arms_w), patch_arms_w, dim=-1)

        d1_16 = torch.clamp_min(float(self.cfg.mud_surface_z) - patch_pos_w[:, :, 2], 0.0).reshape(16)
        u1_16 = (-patch_vel_w[:, :, 2]).reshape(16)
        d1_t = d1_16.reshape(1, 2, 8)
        u1_t = u1_16.reshape(1, 2, 8)

        ch_out = self.channels.step(
            self.prev_d, self.prev_u, d1_t, u1_t, float(dt),
            d_mid=0.5 * (self.prev_d + d1_t), u_mid=0.5 * (self.prev_u + u1_t), release_on_zero=True,
        )
        self.prev_d = d1_t.clone()
        self.prev_u = u1_t.clone()

        in_mud_16 = (ch_out.in_contact & (d1_t > 0.0)).reshape(16)
        sig_b = ch_out.sigma_b.reshape(16)
        q_thix = self.channels.q.reshape(16)
        sig_s = torch.where(in_mud_16, ch_out.sigma_s_gated.reshape(16), torch.zeros_like(sig_b))
        f_n_nonvisc = torch.where(in_mud_16, self.dA * (sig_b + q_thix + sig_s), torch.zeros_like(sig_b))
        c_active = torch.where(in_mud_16, torch.full_like(sig_b, self.c_patch_full), torch.zeros_like(sig_b))

        any_mud = bool(in_mud_16.any().item())
        pc_iters = 0
        pc_nonconv = 0
        lin_res = 0.0

        if not any_mud:
            fz_16 = torch.zeros(16, device=self.device, dtype=torch.float64)
            f_xy_16 = torch.zeros((16, 2), device=self.device, dtype=torch.float64)
            F_tot_w = torch.zeros((2, 3), device=self.device, dtype=torch.float64)
            tau_tot_w = torch.zeros((2, 3), device=self.device, dtype=torch.float64)
            self._last_any_in_mud = False
            self._last_pred_v1 = None
        else:
            # Query LIVE PhysX mass matrix, Jacobians, gravity & Coriolis bias
            M = pv.get_generalized_mass_matrices()[0].to(torch.float64)  # (nv, nv)
            M = 0.5 * (M + M.T)
            J_all = pv.get_jacobians()[0].to(torch.float64)              # (nb or nb-1, 6, nv)
            jac_offset = 0 if J_all.shape[0] == self.robot.num_bodies else -1
            J_feet = torch.stack([J_all[self.foot_body_ids[0] + jac_offset], J_all[self.foot_body_ids[1] + jac_offset]], dim=0)
            Jz = build_patch_vertical_jacobian_torch(J_feet, patch_arms_w)  # (16, nv)

            v0 = torch.cat([rdata.root_lin_vel_w[0], rdata.root_ang_vel_w[0], rdata.joint_vel[0]], dim=0).to(torch.float64)
            nv = M.shape[0]
            ndof = self.robot.num_joints

            # Gravity & Coriolis bias forces (get_gravity_compensation_forces returns +G needed to cancel gravity,
            # so net generalized gravity force is -g_comp; similarly -c_comp)
            tau_bias = torch.zeros(nv, device=self.device, dtype=torch.float64)
            if hasattr(pv, "get_gravity_compensation_forces"):
                tau_bias = tau_bias - pv.get_gravity_compensation_forces()[0].to(torch.float64)
            if hasattr(pv, "get_coriolis_and_centrifugal_compensation_forces"):
                tau_bias = tau_bias - pv.get_coriolis_and_centrifugal_compensation_forces()[0].to(torch.float64)

            # Joint actuator torque from current PD target
            tau_act = torch.zeros(nv, device=self.device, dtype=torch.float64)
            kp = rdata.joint_stiffness[0].to(torch.float64)
            kd = rdata.joint_damping[0].to(torch.float64)
            q_cur = rdata.joint_pos[0].to(torch.float64)
            dq_cur = rdata.joint_vel[0].to(torch.float64)
            q_tgt = rdata.joint_pos_target[0].to(torch.float64)
            tau_pd = kp * (q_tgt - q_cur) - kd * dq_cur
            if hasattr(rdata, "effort_limits"):
                elim = rdata.effort_limits[0].to(torch.float64)
                tau_pd = torch.clamp(tau_pd, -elim, elim)
            tau_act[6 : 6 + ndof] = tau_pd

            kd_diag = torch.zeros(nv, device=self.device, dtype=torch.float64)
            kp_diag = torch.zeros(nv, device=self.device, dtype=torch.float64)
            arm_diag = torch.zeros(nv, device=self.device, dtype=torch.float64)
            if self.include_kd_in_meff:
                kd_diag[6 : 6 + ndof] = kd
                kp_diag[6 : 6 + ndof] = kp
            if hasattr(pv, "get_dof_armatures"):
                arm_diag[6 : 6 + ndof] = pv.get_dof_armatures()[0].to(device=self.device, dtype=torch.float64)
            M_eff = M + torch.diag(arm_diag) + float(dt) * torch.diag(kd_diag) + (float(dt) ** 2) * torch.diag(kp_diag)
            M_eff = 0.5 * (M_eff + M_eff.T)

            # Pre-factorize A = M_eff + h * Jz^T diag(c_active) Jz once for Picard loop
            hc = float(dt) * c_active
            D_visc = (Jz.T * hc.unsqueeze(0)) @ Jz
            A = M_eff + 0.5 * (D_visc + D_visc.T)
            A = 0.5 * (A + A.T)
            L_A, info_A = torch.linalg.cholesky_ex(A, check_errors=False)
            if int(info_A.item()) != 0:
                # Diagonal jitter fallback only if non-SPD (flagged via pc_nonconv)
                L_A = torch.linalg.cholesky(A + 1e-6 * torch.eye(nv, device=self.device, dtype=torch.float64))
                pc_nonconv = 1

            L_Meff, info_M = torch.linalg.cholesky_ex(M_eff, check_errors=False)
            if int(info_M.item()) != 0:
                L_Meff = torch.linalg.cholesky(M_eff + 1e-6 * torch.eye(nv, device=self.device, dtype=torch.float64))
                pc_nonconv = 1

            v_xy_16 = patch_vel_w[:, :, :2].reshape(16, 2)
            f_tan_est = compute_tangential_patch_forces_torch(v_xy_16, d1_16, f_n_nonvisc, self.dA, self.cfg)
            pc_conv = False
            v1_sol = v0.clone()
            f_visc_sol = torch.zeros(16, device=self.device, dtype=torch.float64)

            for it in range(self.max_pc_iters):
                pc_iters = it + 1
                F_nv, tau_nv = assemble_foot_wrenches_torch(f_tan_est, f_n_nonvisc, patch_arms_w)
                w_L = torch.cat([F_nv[0], tau_nv[0]], dim=0)
                w_R = torch.cat([F_nv[1], tau_nv[1]], dim=0)
                tau_mud_nv = J_feet[0].T @ w_L + J_feet[1].T @ w_R

                rhs_free = M_eff @ v0 + float(dt) * (tau_act + tau_bias + tau_mud_nv)
                v_free = torch.cholesky_solve(rhs_free.unsqueeze(-1), L_Meff).squeeze(-1)
                rhs_A = M_eff @ v_free
                v1_sol = torch.cholesky_solve(rhs_A.unsqueeze(-1), L_A).squeeze(-1)
                f_visc_sol = -c_active * (Jz @ v1_sol)

                fz_cand = f_n_nonvisc + f_visc_sol
                f_tan_new = compute_tangential_patch_forces_torch(v_xy_16, d1_16, fz_cand, self.dA, self.cfg)
                tan_diff = float(torch.max(torch.abs(f_tan_new - f_tan_est)).item())
                f_tan_est = f_tan_new
                if tan_diff <= self.pc_tol_N:
                    pc_conv = True
                    break

            if not pc_conv:
                pc_nonconv = 1

            res_vec = A @ v1_sol - rhs_A
            lin_res = float(
                (torch.linalg.norm(res_vec) / (torch.linalg.norm(A, ord="fro") * torch.linalg.norm(v1_sol) + torch.linalg.norm(rhs_A) + 1e-15)).item()
            )
            fz_16 = f_n_nonvisc + f_visc_sol
            f_xy_16 = f_tan_est
            F_tot_w, tau_tot_w = assemble_foot_wrenches_torch(f_xy_16, fz_16, patch_arms_w)

            self._last_any_in_mud = True
            self._last_pred_v1 = v1_sol.detach()
            self._last_Jz = Jz.detach()
            self._last_c_active = c_active.detach()
            self._last_f_visc = f_visc_sol.detach()

        # Transform world wrenches into foot local frames and apply LIVE
        F_b, tau_b = world_wrench_to_body_frame(F_tot_w.unsqueeze(0), tau_tot_w.unsqueeze(0), f_link_quat.unsqueeze(0))
        buf_dtype = self.robot._external_force_b.dtype
        self.robot._external_force_b[:, self._foot_ids_t] = F_b.to(dtype=buf_dtype)
        self.robot._external_torque_b[:, self._foot_ids_t] = tau_b.to(dtype=buf_dtype)
        self.robot.has_external_wrench = bool(
            self.robot._external_force_b.any().item() or self.robot._external_torque_b.any().item()
        )
        self._applied_this_substep = True

        # Per-foot summary (matching BatchedFootWrenchOutput fields needed by MudContactTimeTracker)
        from types import SimpleNamespace
        d_foot_max = torch.max(d1_16.reshape(2, 8), dim=-1).values  # (2,)
        f_suc_foot = torch.sum((self.dA * sig_s).reshape(2, 8), dim=-1)  # (2,)
        wout_ns = SimpleNamespace(
            max_depth_m=d_foot_max.unsqueeze(0).to(torch.float32),
            F_mud_z=F_tot_w[:, 2].unsqueeze(0).to(torch.float32),
            F_hb_z=torch.zeros((1, 2), device=self.device, dtype=torch.float32),
            F_suction_z=f_suc_foot.unsqueeze(0).to(torch.float32),
            F_total_w=F_tot_w.unsqueeze(0).to(torch.float32),
            tau_total_w=tau_tot_w.unsqueeze(0).to(torch.float32),
        )
        return {
            "wout": wout_ns,
            "F_total_w": F_tot_w.unsqueeze(0).to(torch.float32),
            "tau_total_w": tau_tot_w.unsqueeze(0).to(torch.float32),
            "foot_max_sinkage_m": d_foot_max.unsqueeze(0).to(torch.float32),
            "pc_iters": pc_iters,
            "pc_nonconv": pc_nonconv,
            "lin_res": lin_res,
        }

    def measure_post_step_mismatch(self) -> Tuple[float, float]:
        if not self._last_any_in_mud or self._last_pred_v1 is None:
            return 0.0, 0.0
        rdata = self.robot.data
        v_act = torch.cat([rdata.root_lin_vel_w[0], rdata.root_ang_vel_w[0], rdata.joint_vel[0]], dim=0).to(torch.float64)
        v_err = float(torch.max(torch.abs(self._last_pred_v1 - v_act)).item())
        f_visc_act = -self._last_c_active * (self._last_Jz @ v_act)
        f_err = float(torch.max(torch.abs(self._last_f_visc - f_visc_act)).item())
        return v_err, f_err


def run_m39_isaac_closed_loop(
    mode: str,  # "rigid", "mud_ex", "mud_wb_online"
    checkpoint: Path,
    output_dir: Path,
    physics_dt: float,
    duration_s: float,
    speed: float = 1.0,
    seed: int = 42,
    device: str = "cuda:0",
    headless: bool = True,
) -> Dict[str, Any]:
    req_dt = validate_dt(physics_dt)
    decimation = int(round(CONTROL_DT_S / req_dt))
    if decimation < 1 or abs(decimation * req_dt - CONTROL_DT_S) > 1e-7:
        raise ValueError(f"physics_dt={req_dt} does not evenly divide 20 ms control period")

    out_dir = output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint.expanduser().resolve()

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
        from go2_gain.learning import GainRunner

        cfg, agent = restore_configs(ckpt_path)
        configure_forward_replay(cfg, float(speed), float(duration_s) + 0.5)
        cfg.sim.dt = req_dt
        cfg.decimation = decimation
        cfg.sim.render_interval = decimation
        if hasattr(cfg.scene, "contact_forces"):
            cfg.scene.contact_forces.update_period = 0.0

        is_mud = mode in ("mud_ex", "mud_wb_online")
        rigid_ground_note = "default_terrain"
        if is_mud:
            if hasattr(cfg.scene, "terrain"):
                cfg.scene.terrain = None
            if hasattr(cfg, "curriculum") and hasattr(cfg.curriculum, "terrain_levels"):
                cfg.curriculum.terrain_levels = None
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
        else:
            # Rigid ground: avoid S3 Grid/default_environment.usd stall by removing external USD terrain
            # and attaching a local headless static PhysX Cuboid AssetBaseCfg BEFORE make_env (NO second sim.reset()).
            import isaaclab.sim as sim_utils
            from isaaclab.assets import AssetBaseCfg

            orig_pm = getattr(getattr(cfg.scene, "terrain", None), "physics_material", None)
            pm = orig_pm if orig_pm is not None else sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=1.0, restitution=0.0
            )
            if hasattr(cfg.scene, "terrain"):
                cfg.scene.terrain = None
            if hasattr(cfg, "curriculum") and hasattr(cfg.curriculum, "terrain_levels"):
                cfg.curriculum.terrain_levels = None
            cfg.scene.local_rigid_ground = AssetBaseCfg(
                prim_path="/World/local_rigid_ground",
                spawn=sim_utils.CuboidCfg(
                    size=(200.0, 200.0, 0.2),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    physics_material=pm,
                    visual_material=None,
                ),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.1)),
            )
            rigid_ground_note = "local_physx_cuboid_assetbasecfg_z0_no_s3_usd"

        ns = argparse.Namespace(
            task="G1-Gain-Flat-v0",
            num_envs=1,
            seed=seed,
            device=device,
            headless=headless,
            disable_fabric=False,
            video=False,
        )
        env = make_env(ns, cfg, agent)
        unwrapped = env.unwrapped
        sim_ref = unwrapped.sim
        sim_ref._disable_app_control_on_stop_handle = True
        actual_dt = float(sim_ref.get_physics_dt())
        if is_mud:
            _disable_ground_plane_colliders("/World/ground")

        scene = unwrapped.scene
        robot = scene["robot"]
        orig_sensor = scene.sensors["contact_forces"]
        sole = G1SoleGeometry()
        foot_body_ids = [robot.body_names.index(n) for n in FOOT_BODY_NAMES]
        foot_sensor_ids = [orig_sensor.body_names.index(n) for n in FOOT_BODY_NAMES]
        pelvis_id = robot.body_names.index("pelvis")
        torso_id = robot.body_names.index("torso_link")
        body_part = partition_m3_fall_body_indices(robot.body_names, include_ankle_pitch_in_nonfoot_fall=False)
        non_foot_body_ids = body_part["non_foot_body_ids"]
        env_origins = scene.env_origins.to(device=robot.device, dtype=torch.float32)

        mud_cfg = BatchedMudFootConfig(
            params=TABLE_S1_VERTICAL[25],
            assumptions=UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02),
            use_viscous_implicit_06kg=False,
            tangential_control_enabled=True,
        )
        ex_adapter: Optional[IsaacG1MudAdapter] = None
        wb_coupler: Optional[IsaacOnlineWholeBodyMudCoupler] = None
        tracker: Optional[MudContactTimeTracker] = None
        fall_detector = NonFootFallDetector()

        if mode == "mud_ex":
            ex_adapter = IsaacG1MudAdapter(robot, mud_cfg, env_origins=env_origins, sole=sole, enabled=True, dtype=torch.float64)
        elif mode == "mud_wb_online":
            wb_coupler = IsaacOnlineWholeBodyMudCoupler(robot, mud_cfg, env_origins=env_origins, sole=sole)

        if is_mud:
            tracker = MudContactTimeTracker(num_envs=1, device=robot.device, dtype=torch.float32)
            unwrapped._m3_mud_tracker = tracker
            unwrapped._m3_foot_body_ids = foot_body_ids
            scene.sensors["contact_forces"] = MudContactSensorProxy(orig_sensor, tracker, foot_sensor_ids)

        orig_write = scene.write_data_to_sim
        orig_sim_step = sim_ref.step
        orig_update = scene.update
        orig_reset_idx = unwrapped._reset_idx

        timings = {"phys_sim_step_s": 0.0, "mud_solve_s": 0.0, "write_and_update_s": 0.0}
        state: Dict[str, Any] = {
            "recording": False,
            "substep_in_ctrl": 0,
            "sim_time_s": 0.0,
            "last_rec": None,
            "fall_detected": False,
            "fall_time_s": None,
            "fall_reason": "none",
        }
        sub_recs: List[Dict[str, Any]] = []

        def hooked_write() -> None:
            if state["recording"] and state["substep_in_ctrl"] < decimation:
                if ex_adapter is not None:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    rec = ex_adapter.step_and_apply(actual_dt)
                    torch.cuda.synchronize()
                    timings["mud_solve_s"] += time.perf_counter() - t0
                    state["last_rec"] = {
                        "wout": rec.wrench_out,
                        "F_total_w": rec.wrench_out.F_total_w.to(torch.float32),
                        "tau_total_w": rec.wrench_out.tau_total_w.to(torch.float32),
                        "foot_max_sinkage_m": rec.wrench_out.max_depth_m.to(torch.float32),
                        "pc_iters": 0,
                        "pc_nonconv": 0,
                        "lin_res": 0.0,
                    }
                elif wb_coupler is not None:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    state["last_rec"] = wb_coupler.step_and_apply(actual_dt)
                    torch.cuda.synchronize()
                    timings["mud_solve_s"] += time.perf_counter() - t0

            torch.cuda.synchronize()
            tw0 = time.perf_counter()
            orig_write()
            torch.cuda.synchronize()
            if state["recording"]:
                timings["write_and_update_s"] += time.perf_counter() - tw0

        def hooked_sim_step(*s_args: Any, **s_kwargs: Any) -> Any:
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            out = orig_sim_step(*s_args, **s_kwargs)
            torch.cuda.synchronize()
            if state["recording"]:
                timings["phys_sim_step_s"] += time.perf_counter() - ts0
            if ex_adapter is not None and ex_adapter._applied_this_substep:
                ex_adapter.notify_sim_stepped()
            if wb_coupler is not None and wb_coupler._applied_this_substep:
                wb_coupler.notify_sim_stepped()
            return out

        def hooked_update(dt: float) -> Any:
            torch.cuda.synchronize()
            tu0 = time.perf_counter()
            out = orig_update(dt)
            torch.cuda.synchronize()
            if not state["recording"] or state["substep_in_ctrl"] >= decimation:
                return out
            timings["write_and_update_s"] += time.perf_counter() - tu0

            state["sim_time_s"] += float(dt)
            state["substep_in_ctrl"] += 1
            if state["substep_in_ctrl"] >= decimation:
                state["recording"] = False

            rdata = robot.data
            origin = env_origins[0]
            f_pos_rel = rdata.body_link_pos_w[0, foot_body_ids] - origin[None, :]
            f_quat = rdata.body_link_quat_w[0, foot_body_ids]
            center_sink = compute_foot_center_sinkage(f_pos_rel.unsqueeze(0), f_quat.unsqueeze(0), sole=sole, mud_surface_z=0.0)[0]
            orig_f_feet = orig_sensor.data.net_forces_w[0, foot_sensor_ids]

            pelvis_rel = (rdata.body_link_pos_w[0, pelvis_id] - origin).unsqueeze(0)
            pelvis_q = rdata.body_link_quat_w[0, pelvis_id].unsqueeze(0)
            torso_rel = (rdata.body_link_pos_w[0, torso_id] - origin).unsqueeze(0)
            nf_pos_rel = (rdata.body_link_pos_w[0, non_foot_body_ids] - origin[None, :]).unsqueeze(0)
            fdiag = fall_detector.evaluate(pelvis_rel, pelvis_q, torso_rel, nf_pos_rel)
            if (not state["fall_detected"]) and bool(fdiag.fallen[0].item()):
                state["fall_detected"] = True
                state["fall_time_s"] = state["sim_time_s"]
                state["fall_reason"] = str(fdiag.reasons[0])

            v_err, f_err = (0.0, 0.0)
            if wb_coupler is not None:
                v_err, f_err = wb_coupler.measure_post_step_mismatch()

            if is_mud and state["last_rec"] is not None:
                lr = state["last_rec"]
                if tracker is not None:
                    tracker.update(lr["wout"], float(dt))
                foot_F = lr["F_total_w"][0].detach().cpu().numpy()
                foot_tau = lr["tau_total_w"][0].detach().cpu().numpy()
                foot_max_sink = lr["foot_max_sinkage_m"][0].detach().cpu().numpy()
                pc_iters = int(lr["pc_iters"])
                pc_nonconv = int(lr["pc_nonconv"])
                lin_res = float(lr["lin_res"])
            else:
                foot_F = orig_f_feet.detach().cpu().numpy()
                foot_tau = np.full((2, 3), np.nan, dtype=np.float32)
                foot_max_sink = center_sink.detach().cpu().numpy()
                pc_iters = 0
                pc_nonconv = 0
                lin_res = 0.0

            sub_recs.append(
                {
                    "time_s": state["sim_time_s"],
                    "dt_s": float(dt),
                    "root_pos_w": (rdata.root_pos_w[0] - origin).detach().cpu().numpy().copy(),
                    "root_quat_wxyz": rdata.root_quat_w[0].detach().cpu().numpy().copy(),
                    "root_lin_vel_b": rdata.root_lin_vel_b[0].detach().cpu().numpy().copy(),
                    "foot_force_w": foot_F.copy(),
                    "foot_torque_w": foot_tau.copy(),
                    "foot_max_sinkage_m": foot_max_sink.copy(),
                    "foot_center_sinkage_m": center_sink.detach().cpu().numpy().copy(),
                    "orig_sensor_foot_force_w": orig_f_feet.detach().cpu().numpy().copy(),
                    "v_pred_err": v_err,
                    "visc_mismatch_N": f_err,
                    "pc_iters": pc_iters,
                    "pc_nonconv": pc_nonconv,
                    "lin_res": lin_res,
                }
            )
            return out

        def hooked_reset_idx(env_ids: Any) -> None:
            orig_reset_idx(env_ids)
            if ex_adapter is not None:
                ex_adapter.reset(env_ids)
            if wb_coupler is not None:
                wb_coupler.reset(env_ids)
            if tracker is not None:
                tracker.reset(env_ids)

        scene.write_data_to_sim = hooked_write
        sim_ref.step = hooked_sim_step
        scene.update = hooked_update
        unwrapped._reset_idx = hooked_reset_idx

        runner = GainRunner(env, agent, log_dir=None, device=device)
        runner.load(str(ckpt_path), load_optimizer=False, map_location=device)
        policy = runner.get_inference_policy(device=device)

        obs = env.get_observations()
        init_root_pos = (robot.data.root_pos_w[0] - env_origins[0]).detach().cpu().numpy().copy()
        init_root_quat = robot.data.root_quat_w[0].detach().cpu().numpy().copy()
        init_joint_pos = robot.data.joint_pos[0].detach().cpu().numpy().copy()
        init_joint_vel = robot.data.joint_vel[0].detach().cpu().numpy().copy()
        first_obs_policy: Optional[np.ndarray] = None
        first_action: Optional[np.ndarray] = None
        first_command: Optional[np.ndarray] = None
        n_ctrl_steps = int(round(duration_s / CONTROL_DT_S))

        torch.cuda.synchronize()
        t_wall0 = time.perf_counter()
        with torch.inference_mode():
            for cstep in range(n_ctrl_steps):
                actions = policy(obs)
                if cstep == 0:
                    obs_p = obs["policy"] if (isinstance(obs, dict) or hasattr(obs, "get")) and "policy" in obs else obs
                    first_obs_policy = obs_p[0].detach().cpu().numpy().astype(np.float32, copy=True)
                    first_action = actions[0].detach().cpu().numpy().astype(np.float32, copy=True)
                    first_command = unwrapped.command_manager.get_command("base_velocity")[0].detach().cpu().numpy().astype(np.float32, copy=True)
                state["substep_in_ctrl"] = 0
                state["recording"] = True
                obs, _, dones, _ = env.step(actions)
                state["recording"] = False
                if bool(dones[0].item()):
                    break
        torch.cuda.synchronize()
        wall_total_s = time.perf_counter() - t_wall0
        dispatch_sync_s = max(0.0, wall_total_s - timings["phys_sim_step_s"] - timings["mud_solve_s"])

        # Assemble arrays
        t_arr = np.array([r["time_s"] for r in sub_recs], dtype=np.float64)
        dt_arr = np.array([r["dt_s"] for r in sub_recs], dtype=np.float64)
        root_pos = np.stack([r["root_pos_w"] for r in sub_recs], axis=0)
        root_quat = np.stack([r["root_quat_wxyz"] for r in sub_recs], axis=0)
        root_vel_b = np.stack([r["root_lin_vel_b"] for r in sub_recs], axis=0)
        foot_F = np.stack([r["foot_force_w"] for r in sub_recs], axis=0)  # (N, 2, 3)
        foot_tau = np.stack([r["foot_torque_w"] for r in sub_recs], axis=0)
        foot_sink = np.stack([r["foot_max_sinkage_m"] for r in sub_recs], axis=0)
        orig_F = np.stack([r["orig_sensor_foot_force_w"] for r in sub_recs], axis=0)
        v_err_arr = np.array([r["v_pred_err"] for r in sub_recs], dtype=np.float64)
        f_err_arr = np.array([r["visc_mismatch_N"] for r in sub_recs], dtype=np.float64)
        pc_iters_arr = np.array([r["pc_iters"] for r in sub_recs], dtype=np.int32)
        pc_nonconv_arr = np.array([r["pc_nonconv"] for r in sub_recs], dtype=np.int32)

        fz_tot = foot_F[:, 0, 2] + foot_F[:, 1, 2]
        # Attitude roll/pitch from root_quat (wxyz)
        qw, qx, qy, qz = root_quat[:, 0], root_quat[:, 1], root_quat[:, 2], root_quat[:, 3]
        roll_deg = np.degrees(np.arctan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy)))
        pitch_deg = np.degrees(np.arcsin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)))

        npz_path = out_dir / "substeps.npz"
        np.savez_compressed(
            npz_path,
            time_s=t_arr,
            dt_s=dt_arr,
            root_pos_w=root_pos,
            root_quat_wxyz=root_quat,
            root_lin_vel_b=root_vel_b,
            foot_force_w=foot_F,
            foot_torque_w=foot_tau,
            foot_max_sinkage_m=foot_sink,
            orig_sensor_foot_force_w=orig_F,
            v_pred_err=v_err_arr,
            visc_mismatch_N=f_err_arr,
            pc_iters=pc_iters_arr,
            pc_nonconv=pc_nonconv_arr,
            init_root_pos_w=init_root_pos,
            init_root_quat_wxyz=init_root_quat,
            init_joint_pos=init_joint_pos,
            init_joint_vel=init_joint_vel,
            first_obs_policy=first_obs_policy if first_obs_policy is not None else np.zeros(0, dtype=np.float32),
            first_action=first_action if first_action is not None else np.zeros(0, dtype=np.float32),
            first_command=first_command if first_command is not None else np.zeros(3, dtype=np.float32),
        )

        sim_dur = float(np.sum(dt_arr))
        summary = {
            "ok": True,
            "mode": mode,
            "rigid_ground_source": rigid_ground_note if not is_mud else "groundless_mud",
            "init_root_pos_w": [float(x) for x in init_root_pos.tolist()],
            "init_root_quat_wxyz": [float(x) for x in init_root_quat.tolist()],
            "first_command": [float(x) for x in first_command.tolist()] if first_command is not None else None,
            "first_action_l2": float(np.linalg.norm(first_action)) if first_action is not None else None,
            "first_obs_policy_l2": float(np.linalg.norm(first_obs_policy)) if first_obs_policy is not None else None,
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": _file_sha256(ckpt_path),
            "seed": seed,
            "speed_cmd_mps": speed,
            "requested_duration_s": duration_s,
            "actual_sim_duration_s": sim_dur,
            "actual_physics_dt_s": actual_dt,
            "physics_dt_ms": actual_dt * 1000.0,
            "decimation": decimation,
            "n_actual_substeps": len(sub_recs),
            "is_finite": bool(np.all(np.isfinite(root_pos)) and np.all(np.isfinite(fz_tot))),
            "fall_detected": state["fall_detected"],
            "fall_time_s": state["fall_time_s"],
            "fall_reason": state["fall_reason"],
            "orig_sensor_foot_force_max_N": float(np.max(np.linalg.norm(orig_F, axis=-1))),
            "metrics": {
                "peak_force_z_N": float(np.max(fz_tot)),
                "min_force_z_N": float(np.min(fz_tot)),
                "net_impulse_z_Ns": float(np.sum(fz_tot * dt_arr)),
                "pos_impulse_z_Ns": float(np.sum(np.maximum(fz_tot, 0.0) * dt_arr)),
                "neg_impulse_z_Ns": float(np.sum(np.minimum(fz_tot, 0.0) * dt_arr)),
                "max_sinkage_mm": float(np.max(foot_sink) * 1000.0),
                "final_pelvis_z_m": float(root_pos[-1, 2]),
                "final_pelvis_xy_m": [float(root_pos[-1, 0]), float(root_pos[-1, 1])],
                "max_abs_roll_deg": float(np.max(np.abs(roll_deg))),
                "max_abs_pitch_deg": float(np.max(np.abs(pitch_deg))),
                "vx_rmse_body_mps": float(np.sqrt(np.mean((root_vel_b[:, 0] - speed) ** 2))),
                "pc_nonconverged_steps": int(np.sum(pc_nonconv_arr)),
                "pc_iters_max": int(np.max(pc_iters_arr)) if len(pc_iters_arr) > 0 else 0,
                "v_pred_err_rms": float(np.sqrt(np.mean(v_err_arr ** 2))),
                "v_pred_err_max": float(np.max(v_err_arr)),
                "visc_mismatch_rms_N": float(np.sqrt(np.mean(f_err_arr ** 2))),
                "visc_mismatch_max_N": float(np.max(f_err_arr)),
            },
            "timing_and_throughput": {
                "wall_total_s": wall_total_s,
                "phys_sim_step_s": timings["phys_sim_step_s"],
                "mud_solve_s": timings["mud_solve_s"],
                "write_and_update_s": timings["write_and_update_s"],
                "dispatch_and_sync_total_s": dispatch_sync_s,
                "wall_s_per_sim_s": wall_total_s / max(sim_dur, 1e-9),
                "substeps_per_wall_s": len(sub_recs) / max(wall_total_s, 1e-9),
                "mean_phys_us_per_substep": timings["phys_sim_step_s"] * 1e6 / max(len(sub_recs), 1),
                "mean_solve_us_per_substep": timings["mud_solve_s"] * 1e6 / max(len(sub_recs), 1),
                "mean_dispatch_us_per_substep": dispatch_sync_s * 1e6 / max(len(sub_recs), 1),
            },
            "npz_path": str(npz_path),
            "npz_sha256": _file_sha256(npz_path),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[M3.9 Isaac {mode} dt={actual_dt*1000:.5g}ms dur={sim_dur:.3f}s] "
            f"peak={summary['metrics']['peak_force_z_N']:.1f}N sink={summary['metrics']['max_sinkage_mm']:.3f}mm "
            f"imp={summary['metrics']['net_impulse_z_Ns']:.2f}Ns pz={summary['metrics']['final_pelvis_z_m']:.5f}m "
            f"nonconv={summary['metrics']['pc_nonconverged_steps']} wall={wall_total_s:.2f}s "
            f"(phys={timings['phys_sim_step_s']:.2f}s solve={timings['mud_solve_s']:.2f}s disp={dispatch_sync_s:.2f}s)",
            flush=True,
        )
        return summary
    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        print(f"[M3.9 Isaac ERROR] {exc}\n{tb}", flush=True)
        (out_dir / "error.txt").write_text(tb, encoding="utf-8")
        raise
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        safe_close_sim_and_app(sim_ref, simulation_app)


def main() -> None:
    parser = argparse.ArgumentParser(description="M3.9 Real Isaac Lab Single-Env Closed-Loop Evaluation.")
    parser.add_argument("--mode", choices=["rigid", "mud_ex", "mud_wb_online"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--physics-dt", type=float, required=True)
    parser.add_argument("--duration", type=float, default=0.40)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--headless", action="store_true", default=True)
    args = parser.parse_args()
    run_m39_isaac_closed_loop(
        mode=args.mode,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        physics_dt=args.physics_dt,
        duration_s=args.duration,
        speed=args.speed,
        seed=args.seed,
        device=args.device,
        headless=args.headless,
    )


if __name__ == "__main__":
    main()
