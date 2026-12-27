"""Per-environment ankle trajectories for straight-line G1 evaluation."""

import numpy as np


def lead_crossings(left_ahead, valid, time_s, warmup_s=2.0, deadband_m=0.05):
    """Count changes between opposite sides of the deadband after warmup."""
    previous = np.zeros(valid.shape[1], dtype=np.int8)
    left = np.zeros_like(previous, dtype=np.int32)
    right = np.zeros_like(left)
    for distance, active in zip(left_ahead[time_s >= warmup_s], valid[time_s >= warmup_s], strict=True):
        left_leads = active & (distance > deadband_m)
        right_leads = active & (distance < -deadband_m)
        left += left_leads & (previous == -1)
        right += right_leads & (previous == 1)
        previous[left_leads] = 1
        previous[right_leads] = -1
    return left, right


class FootTrace:
    """Collect post-physics samples before auto-reset and mask later episodes."""

    def __init__(self, dt, speed):
        self.dt = dt
        self.speed = speed
        self.samples = []

    def append(self, extras, active, terminated):
        import torch

        ankle, root, heading = extras["evaluation_foot_pose"]
        contact = extras["evaluation_feet"]
        self.samples.append(torch.column_stack((
            ankle.flatten(1), root, heading, contact, extras["evaluation_vx"],
            active, active & terminated,
        )))

    def save(self, path):
        import torch

        packed = torch.stack(self.samples).cpu().numpy()
        valid = packed[..., 13].astype(bool)
        falls = packed[..., 14].astype(bool)
        ankle = packed[..., :6].reshape(*valid.shape, 2, 3)
        root = packed[..., 6:9]
        heading = packed[..., 9]
        contact = packed[..., 10:12].astype(bool) & valid[..., None]
        displacement = ankle - root[..., None, :]
        forward = (
            displacement[..., 0] * np.cos(heading[..., None])
            + displacement[..., 1] * np.sin(heading[..., None])
        )
        time_s = np.arange(1, len(packed) + 1) * self.dt
        left, right = lead_crossings(forward[..., 0] - forward[..., 1], valid, time_s)
        np.savez_compressed(
            path, time_s=time_s, dt=self.dt, command_vx_m_s=self.speed,
            foot_order=np.array(["left", "right"]), valid=valid, falls=falls,
            ankle_world_xyz_m=np.where(valid[..., None, None], ankle, np.nan),
            root_world_xyz_m=np.where(valid[..., None], root, np.nan),
            heading_rad=np.where(valid, heading, np.nan), contact=contact,
            ankle_forward_m=np.where(valid[..., None], forward, np.nan),
            body_vx_m_s=np.where(valid, packed[..., 12], np.nan),
            left_crossings=left, right_crossings=right,
        )
        return {
            "file": path.name,
            "warmup_s": 2.0,
            "deadband_m": 0.05,
            "left_crossings": int(left.sum()),
            "right_crossings": int(right.sum()),
            "envs_with_crossings_in_both_directions": int(((left > 0) & (right > 0)).sum()),
        }
