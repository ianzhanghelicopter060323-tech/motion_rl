"""Pure PyTorch wrench frame transforms, analytic rigid-body expectations, and output guards for M2.

No Isaac Sim / Isaac Lab dependency; unit-testable locally on CPU and reused by GPU probes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch import Tensor

from .batched_foot import quat_wxyz_to_rotmat


def world_wrench_to_body_frame(
    force_w: Tensor,
    torque_w: Tensor,
    quat_wxyz: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Transform world-frame (force_w, torque_w) into body/link local frame: v_b = R(q)^T @ v_w.

    Args:
        force_w: (..., 3)
        torque_w: (..., 3)
        quat_wxyz: (..., 4) Isaac Lab wxyz quaternion
    """
    R = quat_wxyz_to_rotmat(quat_wxyz)  # (..., 3, 3)
    force_b = torch.einsum("...ji,...j->...i", R, force_w)
    torque_b = torch.einsum("...ji,...j->...i", R, torque_w)
    return force_b, torque_b


def body_wrench_to_world_frame(
    force_b: Tensor,
    torque_b: Tensor,
    quat_wxyz: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Transform body/link local-frame (force_b, torque_b) into world frame: v_w = R(q) @ v_b."""
    R = quat_wxyz_to_rotmat(quat_wxyz)
    force_w = torch.einsum("...ij,...j->...i", R, force_b)
    torque_w = torch.einsum("...ij,...j->...i", R, torque_b)
    return force_w, torque_w


def compute_eccentric_torque_w(
    apply_pos_w: Tensor,
    com_pos_w: Tensor,
    force_w: Tensor,
) -> Tensor:
    """Compute world-frame torque about COM: tau_w = (r_apply - r_com) x F_w."""
    return torch.linalg.cross(apply_pos_w - com_pos_w, force_w, dim=-1)


def box_principal_inertia(mass: float, sx: float, sy: float, sz: float) -> Tuple[float, float, float]:
    """Analytic principal moments of inertia [kg*m^2] of a uniform cuboid (sx, sy, sz)."""
    c = float(mass) / 12.0
    return (
        c * (sy * sy + sz * sz),
        c * (sx * sx + sz * sz),
        c * (sx * sx + sy * sy),
    )


def expected_linear_velocity_delta(
    force_w: Tensor,
    mass: float,
    gravity_w: Tensor,
    dt: float,
) -> Tensor:
    """Expected single-step linear velocity increment dv_w = (F_w / m + g_w) * dt."""
    return (force_w / float(mass) + gravity_w) * float(dt)


def expected_angular_velocity_delta(
    torque_w: Tensor,
    quat_wxyz: Tensor,
    inertia_diag_b: Tensor,
    dt: float,
) -> Tensor:
    """Expected single-step angular velocity increment from rest: dw_w = (R I_b^-1 R^T) tau_w * dt."""
    R = quat_wxyz_to_rotmat(quat_wxyz)  # (..., 3, 3)
    tau_b = torch.einsum("...ji,...j->...i", R, torque_w)
    dw_b = (tau_b / inertia_diag_b) * float(dt)
    dw_w = torch.einsum("...ij,...j->...i", R, dw_b)
    return dw_w


def world_angular_momentum(
    ang_vel_w: Tensor,
    quat_wxyz: Tensor,
    inertia_diag_b: Tensor,
) -> Tensor:
    """Compute world-frame angular momentum L_w = R (I_b (R^T w_w))."""
    R = quat_wxyz_to_rotmat(quat_wxyz)
    w_b = torch.einsum("...ji,...j->...i", R, ang_vel_w)
    L_b = inertia_diag_b * w_b
    return torch.einsum("...ij,...j->...i", R, L_b)


def validate_fresh_output_dir(output_dir: Path, allow_overwrite: bool = False) -> Path:
    """Ensure output directory does not silently overwrite historical results."""
    resolved = output_dir.expanduser().resolve()
    if resolved.exists():
        if not resolved.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {resolved}")
        existing = list(resolved.iterdir())
        if existing and not allow_overwrite:
            raise FileExistsError(
                f"Output directory is non-empty ({len(existing)} entries): {resolved}. "
                "Use a fresh --output-dir to protect historical runs (or pass --allow-overwrite)."
            )
    return resolved
