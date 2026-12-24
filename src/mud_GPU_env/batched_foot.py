"""Batched PyTorch dual-foot 4x2 zoned mud model matching E4 engineering coupling.

Strictly separates:
  - Frozen D4-A normal constitutive channel per patch (`BatchedScalarMudChannel`)
  - E4 engineering implicit-Euler 0.6 kg viscous dashpot approximation (`use_viscous_implicit_06kg`)
  - [Bounded Tangential Engineering Control] (`tangential_control_enabled`)
  - Optional hard-bottom control (OFF by default, `hard_bottom_z_m=None`)

Coordinate, quaternion, and interface contract:
  - World frame: right-handed Cartesian, +z UP, virtual mud surface at `z = mud_surface_z` (default 0.0 m).
  - Patch immersion depth `d = max(0, mud_surface_z - r_w_z) >= 0` [m] (downward positive).
  - Patch vertical intrusion velocity `u = -v_w_z` [m/s] (downward positive).
  - Quaternions: Isaac Lab convention `wxyz` (`[w, x, y, z]`), normalized internally.
  - Batch layout: `(E, 2, ...)` where axis 1 is `[left_foot, right_foot]` and patch grid is
    `nx * ny` (default `4 * 2 = 8` patches/foot, `meshgrid(xc, yc, indexing="ij")`).
  - Torque `tau_total_w` is computed about `foot_com_pos_w` (matching MuJoCo `xipos` / Isaac `body_com_pos_w`).
  - Hot path (`step`) contains zero per-env Python loops and zero host-device round trips.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
from torch import Tensor

from .batched_d4a import BatchedChannelOutput, BatchedScalarMudChannel
from .params import BatchedMudFootConfig, G1SoleGeometry


def quat_wxyz_to_rotmat(q_wxyz: Tensor) -> Tensor:
    """Convert Isaac Lab wxyz quaternion (..., 4) to 3x3 rotation matrix (..., 3, 3)."""
    norm = torch.linalg.norm(q_wxyz, dim=-1, keepdim=True).clamp_min(1e-12)
    q = q_wxyz / norm
    w, x, y, z = q.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    row0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1)
    row1 = torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1)
    row2 = torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


@dataclass
class BatchedFootWrenchOutput:
    F_total_w: Tensor        # (E, 2, 3) [N]
    tau_total_w: Tensor      # (E, 2, 3) [N*m] about foot_com_pos_w
    F_mud_z: Tensor          # (E, 2) [N]
    F_hb_z: Tensor           # (E, 2) [N]
    F_suction_z: Tensor      # (E, 2) [N]
    F_tan_xy: Tensor         # (E, 2, 2) [N]
    max_depth_m: Tensor      # (E, 2) [m]
    submerged_area_m2: Tensor  # (E, 2) [m^2]
    hard_bottom_hit: Tensor  # (E, 2) bool
    patch_depths_m: Tensor   # (E, 2, P) [m]
    channel_out: BatchedChannelOutput


class BatchedDualFootMudModel:
    """Batched (num_envs, 2, nx*ny) dual-foot mud model for CPU double & CUDA float32."""

    def __init__(
        self,
        num_envs: int,
        cfg: BatchedMudFootConfig,
        sole: G1SoleGeometry = G1SoleGeometry(),
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float64,
    ):
        if num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        self.num_envs = int(num_envs)
        self.num_feet = 2
        self.cfg = cfg
        self.sole = sole
        self.nx = int(cfg.nx)
        self.ny = int(cfg.ny)
        self.n_patches = self.nx * self.ny
        self.patch_area = float(sole.flat_area) / float(self.n_patches)
        self.device = torch.device(device)
        self.dtype = dtype

        # Build local patch centers matching e4_mujoco/mud_coupling.py::ZonedMudFoot (indexing='ij')
        xs = torch.linspace(sole.x_min, sole.x_max, self.nx + 1, dtype=self.dtype, device=self.device)
        ys = torch.linspace(-sole.y_half, sole.y_half, self.ny + 1, dtype=self.dtype, device=self.device)
        xc = 0.5 * (xs[:-1] + xs[1:])
        yc = 0.5 * (ys[:-1] + ys[1:])
        XX, YY = torch.meshgrid(xc, yc, indexing="ij")
        ZZ = torch.full((self.n_patches,), float(sole.z_sole), dtype=self.dtype, device=self.device)
        self.pts_local = torch.stack((XX.reshape(-1), YY.reshape(-1), ZZ), dim=-1)  # (P, 3)

        self.channels = BatchedScalarMudChannel(
            batch_shape=(self.num_envs, self.num_feet, self.n_patches),
            params=cfg.params,
            assumptions=cfg.assumptions,
            sigma_Y_mode=cfg.sigma_Y_mode,
            device=self.device,
            dtype=self.dtype,
        )
        self.prev_d = torch.zeros((self.num_envs, self.num_feet, self.n_patches), dtype=self.dtype, device=self.device)
        self.prev_u = torch.zeros((self.num_envs, self.num_feet, self.n_patches), dtype=self.dtype, device=self.device)

    def reset(self, env_ids: Optional[Union[Tensor, Sequence[int]]] = None) -> None:
        """Reset all environments (env_ids=None) or only the specified environment indices/mask."""
        self.channels.reset(env_ids)
        if env_ids is None:
            self.prev_d.zero_()
            self.prev_u.zero_()
            return

        if not isinstance(env_ids, Tensor):
            idx = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        else:
            idx = env_ids.to(device=self.device)
        if idx.numel() == 0:
            return
        self.prev_d[idx] = 0.0
        self.prev_u[idx] = 0.0

    def step(
        self,
        foot_pos_w: Tensor,
        foot_quat_wxyz: Tensor,
        foot_lin_vel_w: Tensor,
        foot_ang_vel_w: Tensor,
        dt: float,
        foot_com_pos_w: Optional[Tensor] = None,
    ) -> BatchedFootWrenchOutput:
        """Advance dual-foot mud states by dt and compute world-frame wrenches about foot_com_pos_w.

        Args:
            foot_pos_w: (E, 2, 3) foot link origin in world frame [m] (e.g. ankle_roll_link pos).
            foot_quat_wxyz: (E, 2, 4) foot orientation quaternion in Isaac Lab wxyz convention.
            foot_lin_vel_w: (E, 2, 3) foot COM linear velocity in world frame [m/s].
            foot_ang_vel_w: (E, 2, 3) foot angular velocity in world frame [rad/s].
            dt: positive physics substep duration [s].
            foot_com_pos_w: optional (E, 2, 3) foot COM position in world frame [m]; defaults to foot_pos_w.
        """
        if dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {dt}")

        pos_w = foot_pos_w.to(device=self.device, dtype=self.dtype)
        quat_w = foot_quat_wxyz.to(device=self.device, dtype=self.dtype)
        com_w = pos_w if foot_com_pos_w is None else foot_com_pos_w.to(device=self.device, dtype=self.dtype)
        lin_v = foot_lin_vel_w.to(device=self.device, dtype=self.dtype)
        ang_v = foot_ang_vel_w.to(device=self.device, dtype=self.dtype)

        R = quat_wxyz_to_rotmat(quat_w)  # (E, 2, 3, 3)
        # World coordinates of all patches: (E, 2, P, 3)
        r_w = pos_w.unsqueeze(-2) + torch.einsum("efij,pj->efpi", R, self.pts_local)
        arm = r_w - com_w.unsqueeze(-2)  # (E, 2, P, 3)
        v_w = lin_v.unsqueeze(-2) + torch.linalg.cross(ang_v.unsqueeze(-2).expand_as(arm), arm, dim=-1)

        d1 = torch.clamp_min(float(self.cfg.mud_surface_z) - r_w[..., 2], 0.0)  # (E, 2, P)
        u1 = -v_w[..., 2]  # downward positive

        d_mid = 0.5 * (self.prev_d + d1)
        u_mid = 0.5 * (self.prev_u + u1)
        ch_out = self.channels.step(
            self.prev_d, self.prev_u, d1, u1, float(dt),
            d_mid=d_mid, u_mid=u_mid, release_on_zero=True,
        )
        self.prev_d = d1
        self.prev_u = u1

        zeros_p = torch.zeros_like(d1)
        in_mud = ch_out.in_contact & (d1 > 0.0)

        if self.cfg.suction_enabled:
            sig_s = torch.where(in_mud, ch_out.sigma_s_gated, zeros_p)
        else:
            sig_s = zeros_p
            # Mirror ZonedMudFoot: explicitly clear suction state when suction_enabled=False
            self.channels.s = torch.where(in_mud, zeros_p, self.channels.s)
            self.channels.suction_active = torch.where(
                in_mud, torch.zeros_like(self.channels.suction_active), self.channels.suction_active
            )

        Lc = float(self.cfg.assumptions.Lc)
        eta_inf = float(self.cfg.params.eta_inf)
        if self.cfg.use_viscous_implicit_06kg:
            c_patch = self.patch_area * eta_inf / Lc
            m_patch_eff = max(float(self.cfg.ankle_eff_mass_kg) / float(self.n_patches), 1e-4)
            u_visc = u1 / (1.0 + float(dt) * c_patch / m_patch_eff)
        else:
            u_visc = u1
        sig_visc = eta_inf * (u_visc / Lc)
        sig_n = ch_out.sigma_b + self.channels.q + sig_visc + sig_s
        fz_mud = torch.where(in_mud, self.patch_area * sig_n, zeros_p)
        f_suc_z = self.patch_area * sig_s

        # Optional hard-bottom control (OFF by default)
        if self.cfg.hard_bottom_z_m is not None:
            hb_mask = d1 > float(self.cfg.hard_bottom_z_m)
            pen = torch.clamp_min(d1 - float(self.cfg.hard_bottom_z_m), 0.0)
            fz_hb = torch.where(
                hb_mask,
                (float(self.cfg.hard_k_N_per_m) / self.n_patches) * pen
                + (float(self.cfg.hard_c_Ns_per_m) / self.n_patches) * torch.clamp_min(u1, 0.0),
                zeros_p,
            )
            hard_bottom_hit = hb_mask.any(dim=-1)
        else:
            fz_hb = zeros_p
            hard_bottom_hit = torch.zeros((self.num_envs, self.num_feet), dtype=torch.bool, device=self.device)

        # [Bounded Tangential Engineering Control]
        if self.cfg.tangential_control_enabled:
            v_xy = v_w[..., :2]  # (E, 2, P, 2)
            v_norm = torch.linalg.norm(v_xy, dim=-1)  # (E, 2, P)
            tan_active = (d1 > 0.0) & (v_norm > 1e-9)
            fn_pos = torch.clamp_min(fz_mud + fz_hb, 0.0)
            f_coul = float(self.cfg.mu_tan) * fn_pos
            f_visc = (
                float(self.cfg.c_tan_Pa_s_per_m)
                * self.patch_area
                * torch.clamp_max(d1 / Lc, 1.0)
                * v_norm
            )
            cap = 1.5 * torch.clamp_min(fn_pos, 50.0)
            f_mag = torch.minimum(f_coul + f_visc, cap)
            denom = v_norm + float(self.cfg.v_tan_eps)
            scale = torch.where(tan_active, -f_mag / denom, zeros_p)
            f_xy = scale.unsqueeze(-1) * v_xy  # (E, 2, P, 2)
        else:
            f_xy = torch.zeros((self.num_envs, self.num_feet, self.n_patches, 2), dtype=self.dtype, device=self.device)

        fz_tot_patch = fz_mud + fz_hb
        f_patch = torch.cat((f_xy, fz_tot_patch.unsqueeze(-1)), dim=-1)  # (E, 2, P, 3)

        F_mud_z = fz_mud.sum(dim=-1)
        F_hb_z = fz_hb.sum(dim=-1)
        F_suction_z = f_suc_z.sum(dim=-1)
        F_tan_xy = f_xy.sum(dim=-2)
        F_total_w = f_patch.sum(dim=-2)  # (E, 2, 3)
        tau_total_w = torch.linalg.cross(arm, f_patch, dim=-1).sum(dim=-2)  # (E, 2, 3)

        max_depth_m = d1.max(dim=-1).values
        submerged_area_m2 = (d1 > 0.0).to(self.dtype).sum(dim=-1) * self.patch_area

        return BatchedFootWrenchOutput(
            F_total_w=F_total_w,
            tau_total_w=tau_total_w,
            F_mud_z=F_mud_z,
            F_hb_z=F_hb_z,
            F_suction_z=F_suction_z,
            F_tan_xy=F_tan_xy,
            max_depth_m=max_depth_m,
            submerged_area_m2=submerged_area_m2,
            hard_bottom_hit=hard_bottom_hit,
            patch_depths_m=d1,
            channel_out=ch_out,
        )
