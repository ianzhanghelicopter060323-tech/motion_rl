"""Reusable Isaac Lab physics-substep mud adapter for Unitree G1 (M2-B).

Key guarantees:
  - Uses M1 `BatchedDualFootMudModel` on the robot's device/dtype.
  - Reads `body_link_pos_w`, `body_link_quat_w` (wxyz), `body_com_pos_w`,
    `body_com_lin_vel_w`, `body_com_ang_vel_w` for `left_ankle_roll_link` and `right_ankle_roll_link`.
  - Accounts for per-environment `env_origins` so each env's virtual mud surface is at
    `z = env_origins[:, 2] + cfg.mud_surface_z`.
  - Transforms world wrenches (F_w, tau_w about foot COM) into each foot's local link frame
    (`is_global=False`), rejecting conflicting `_use_global_wrench_frame=True` or
    `uses_external_wrench_positions=True` (which would alter COM torque lever arms).
  - Baseline-snapshot wrench merging:
      1) `step_and_apply()` snapshots pre-existing foot wrench buffers (`_saved_base_{force,torque}_b`)
         and writes `base + mud` without floating-point subtraction drift.
      2) `notify_sim_stepped()` immediately restores the pre-existing foot wrench baseline, so
         no mud force ever lingers between substeps or turns negative if `robot.reset()` runs first.
      3) Calling `step_and_apply()` twice without `notify_sim_stepped()` raises RuntimeError.
      4) `reset(env_ids)` is safe regardless of whether `robot.reset(env_ids)` was called before or after.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from .batched_foot import BatchedDualFootMudModel, BatchedFootWrenchOutput
from .params import BatchedMudFootConfig, G1SoleGeometry
from .wrench_utils import world_wrench_to_body_frame

FOOT_BODY_NAMES: Tuple[str, str] = ("left_ankle_roll_link", "right_ankle_roll_link")


@dataclass
class AdapterStepRecord:
    wrench_out: BatchedFootWrenchOutput
    mud_force_b: Tensor              # (E, 2, 3) applied in foot local frame
    mud_torque_b: Tensor             # (E, 2, 3) applied in foot local frame
    external_disturbance_detected: bool
    enabled: bool


class IsaacG1MudAdapter:
    """Physics-substep adapter bridging Isaac Lab G1 Articulation and BatchedDualFootMudModel."""

    def __init__(
        self,
        robot: Any,
        cfg: BatchedMudFootConfig,
        env_origins: Optional[Tensor] = None,
        sole: G1SoleGeometry = G1SoleGeometry(),
        foot_body_names: Sequence[str] = FOOT_BODY_NAMES,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ):
        if len(foot_body_names) != 2:
            raise ValueError(f"Expected exactly 2 foot body names, got {foot_body_names}")

        self.robot = robot
        self.cfg = cfg
        self.sole = sole
        self.foot_body_names = tuple(foot_body_names)
        self.enabled = bool(enabled)
        self.dtype = dtype

        body_names = list(robot.body_names)
        self.foot_body_ids: Tuple[int, int] = tuple(self._resolve_body_id(body_names, n) for n in self.foot_body_names)  # type: ignore[assignment]
        self.device = torch.device(robot.device)
        self.num_envs = int(robot.num_instances)

        self._foot_ids_t = torch.tensor(self.foot_body_ids, dtype=torch.long, device=self.device)
        if env_origins is None:
            self.env_origins = torch.zeros((self.num_envs, 3), dtype=self.dtype, device=self.device)
        else:
            self.env_origins = env_origins.to(device=self.device, dtype=self.dtype)
            if self.env_origins.shape != (self.num_envs, 3):
                raise ValueError(f"env_origins shape {tuple(self.env_origins.shape)} != ({self.num_envs}, 3)")

        self.model = BatchedDualFootMudModel(
            num_envs=self.num_envs,
            cfg=cfg,
            sole=sole,
            device=self.device,
            dtype=self.dtype,
        )

        buf_dtype = self.robot._external_force_b.dtype
        self._saved_base_force_b = torch.zeros((self.num_envs, 2, 3), dtype=buf_dtype, device=self.device)
        self._saved_base_torque_b = torch.zeros((self.num_envs, 2, 3), dtype=buf_dtype, device=self.device)
        self._applied_total_force_b = torch.zeros((self.num_envs, 2, 3), dtype=buf_dtype, device=self.device)
        self._applied_total_torque_b = torch.zeros((self.num_envs, 2, 3), dtype=buf_dtype, device=self.device)
        self._env_wrench_active = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        self._applied_this_substep = False

    @staticmethod
    def _resolve_body_id(body_names: Sequence[str], name: str) -> int:
        if name not in body_names:
            raise ValueError(f"Required foot body {name!r} not found in robot.body_names")
        return int(body_names.index(name))

    def _refresh_has_external_wrench(self) -> None:
        """Set robot.has_external_wrench based on ALL bodies, never disabling unrelated disturbances."""
        has_any = bool(
            self.robot._external_force_b.any().item() or self.robot._external_torque_b.any().item()
        )
        self.robot.has_external_wrench = has_any

    def _check_wrench_compatibility(self) -> None:
        if getattr(self.robot, "_use_global_wrench_frame", False):
            raise RuntimeError(
                "Robot asset has _use_global_wrench_frame=True, which conflicts with IsaacG1MudAdapter's "
                "local-frame (is_global=False) wrench merging. Unify external wrench frame before stepping."
            )
        if getattr(self.robot, "uses_external_wrench_positions", False):
            raise RuntimeError(
                "Robot asset has uses_external_wrench_positions=True, which alters COM torque lever arms "
                "for pre-computed mud COM torques. Disable external wrench positions or handle explicitly."
            )

    def _resolve_env_indices(self, env_ids: Optional[Union[Tensor, Sequence[int]]]) -> Tensor:
        if env_ids is None:
            return torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        if isinstance(env_ids, Tensor):
            idx = env_ids.to(device=self.device)
            if idx.dtype == torch.bool:
                return torch.nonzero(idx, as_tuple=False).reshape(-1)
            return idx.to(dtype=torch.long).reshape(-1)
        return torch.as_tensor(list(env_ids), dtype=torch.long, device=self.device)

    def clear_mud_wrench(self, env_ids: Optional[Union[Tensor, Sequence[int]]] = None) -> None:
        """Restore pre-mud foot baseline buffers for active envs without ever creating negative ghost forces.

        If `notify_sim_stepped()` already restored the baseline, or if `robot.reset(env_ids)` already
        zeroed the buffer externally, this safely avoids writing any stale or inverted force.
        """
        self._check_wrench_compatibility()
        idx = self._resolve_env_indices(env_ids)
        if idx.numel() == 0:
            return

        active_idx = idx[self._env_wrench_active[idx]]
        if active_idx.numel() > 0:
            cur_f = self.robot._external_force_b[active_idx[:, None], self._foot_ids_t]
            cur_t = self.robot._external_torque_b[active_idx[:, None], self._foot_ids_t]
            # Only restore saved baseline if the buffer still matches our applied wrench
            # (if robot.reset() already zeroed it externally, leave the external reset untouched).
            matches_applied = (
                torch.isclose(cur_f, self._applied_total_force_b[active_idx], atol=1e-6, rtol=1e-5).all(dim=(-2, -1))
                & torch.isclose(cur_t, self._applied_total_torque_b[active_idx], atol=1e-6, rtol=1e-5).all(dim=(-2, -1))
            )
            restore_idx = active_idx[matches_applied]
            if restore_idx.numel() > 0:
                self.robot._external_force_b[restore_idx[:, None], self._foot_ids_t] = self._saved_base_force_b[restore_idx]
                self.robot._external_torque_b[restore_idx[:, None], self._foot_ids_t] = self._saved_base_torque_b[restore_idx]
            self._env_wrench_active[active_idx] = False
            self._saved_base_force_b[active_idx] = 0.0
            self._saved_base_torque_b[active_idx] = 0.0
            self._applied_total_force_b[active_idx] = 0.0
            self._applied_total_torque_b[active_idx] = 0.0

        self._refresh_has_external_wrench()

    def reset(self, env_ids: Optional[Union[Tensor, Sequence[int]]] = None) -> None:
        """Reset mud history and clear pending mud wrench for specified envs (or all if None).

        Safe regardless of whether `robot.reset(env_ids)` is called before or after `adapter.reset(env_ids)`.
        """
        self.clear_mud_wrench(env_ids)
        self.model.reset(env_ids)
        if env_ids is None:
            self._applied_this_substep = False

    def notify_sim_stepped(self) -> None:
        """Call immediately after `sim.step()`: restores foot baseline buffers and unlocks next substep."""
        self.clear_mud_wrench(env_ids=None)
        self._applied_this_substep = False

    def _read_foot_kinematics(self) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Read foot link pos, wxyz quat, COM pos, COM lin/ang vel relative to env_origins."""
        rdata = self.robot.data
        fids = self._foot_ids_t
        origin = self.env_origins.unsqueeze(1)  # (E, 1, 3)

        link_pos_w = rdata.body_link_pos_w[:, fids].to(device=self.device, dtype=self.dtype) - origin
        link_quat_wxyz = rdata.body_link_quat_w[:, fids].to(device=self.device, dtype=self.dtype)
        com_pos_w = rdata.body_com_pos_w[:, fids].to(device=self.device, dtype=self.dtype) - origin
        com_lin_vel_w = rdata.body_com_lin_vel_w[:, fids].to(device=self.device, dtype=self.dtype)
        com_ang_vel_w = rdata.body_com_ang_vel_w[:, fids].to(device=self.device, dtype=self.dtype)
        return link_pos_w, link_quat_wxyz, com_pos_w, com_lin_vel_w, com_ang_vel_w

    def step_and_apply(self, dt: float) -> AdapterStepRecord:
        """Compute mud wrench once for the current physics substep and merge onto foot baseline buffers.

        Must be called at most once per physics substep; call `notify_sim_stepped()` right after `sim.step()`.
        """
        if self._applied_this_substep:
            raise RuntimeError(
                "Duplicate mud wrench application in the same physics substep! "
                "Call notify_sim_stepped() after sim.step() before calling step_and_apply() again."
            )
        self._check_wrench_compatibility()

        link_pos_rel, link_quat_wxyz, com_pos_rel, com_lin_vel_w, com_ang_vel_w = self._read_foot_kinematics()
        wrench_out = self.model.step(
            foot_pos_w=link_pos_rel,
            foot_quat_wxyz=link_quat_wxyz,
            foot_lin_vel_w=com_lin_vel_w,
            foot_ang_vel_w=com_ang_vel_w,
            dt=float(dt),
            foot_com_pos_w=com_pos_rel,
        )

        if self.enabled:
            mud_f_b, mud_t_b = world_wrench_to_body_frame(
                wrench_out.F_total_w, wrench_out.tau_total_w, link_quat_wxyz
            )
        else:
            mud_f_b = torch.zeros((self.num_envs, 2, 3), dtype=self.dtype, device=self.device)
            mud_t_b = torch.zeros((self.num_envs, 2, 3), dtype=self.dtype, device=self.device)

        # Snapshot pre-existing foot wrench baseline before adding mud contribution
        buf_dtype = self.robot._external_force_b.dtype
        base_f = self.robot._external_force_b[:, self._foot_ids_t].clone()
        base_t = self.robot._external_torque_b[:, self._foot_ids_t].clone()
        ext_detected = bool(
            (base_f.abs().max().item() > 1e-12) or (base_t.abs().max().item() > 1e-12)
        )

        total_f = base_f + mud_f_b.to(dtype=buf_dtype)
        total_t = base_t + mud_t_b.to(dtype=buf_dtype)

        self._saved_base_force_b = base_f
        self._saved_base_torque_b = base_t
        self._applied_total_force_b = total_f.clone()
        self._applied_total_torque_b = total_t.clone()
        self._env_wrench_active.fill_(True)

        self.robot._external_force_b[:, self._foot_ids_t] = total_f
        self.robot._external_torque_b[:, self._foot_ids_t] = total_t
        self._refresh_has_external_wrench()
        self._applied_this_substep = True

        return AdapterStepRecord(
            wrench_out=wrench_out,
            mud_force_b=mud_f_b,
            mud_torque_b=mud_t_b,
            external_disturbance_detected=ext_detected,
            enabled=self.enabled,
        )
