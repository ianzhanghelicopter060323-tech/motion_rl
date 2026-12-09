"""Simulator-independent mapping from raw joint-policy actions to physical setpoints."""

import torch


def joint_setpoints(actions, default_pos, base_kp, base_kd, pos_scale, gain_scale, kp_range, kd_range):
    pos_action, p_action, d_action = actions.split(default_pos.shape[-1], dim=-1)
    q_ref = default_pos + pos_scale * pos_action
    kp = torch.clamp(base_kp + gain_scale * p_action, *kp_range)
    kd = torch.clamp(base_kd + gain_scale * d_action, *kd_range)
    return q_ref, kp, kd
