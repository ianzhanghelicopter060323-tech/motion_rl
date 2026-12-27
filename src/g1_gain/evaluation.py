"""First-episode diagnostics for G1 locomotion."""

import torch

from .gait import MIN_STEP_ADVANTAGE, foot_landings
from .rewards import SupportTracker


def first_sustained_drop(smoothed, start, cutoff, window):
    """Require consecutive recorded iterations below the plateau threshold."""
    streak = 0
    for step in sorted(smoothed):
        if step < start:
            continue
        if step - 1 not in smoothed:
            streak = 0
        streak = streak + 1 if smoothed[step] < cutoff else 0
        if streak == window:
            return step - window + 1
    return None


def sample_gain_replay(env):
    """Snapshot control data before auto-reset, including the terminal step."""
    term = env.action_manager.get_term("joint_gain")
    data = env.scene["robot"].data
    kp, kd = data.joint_stiffness, data.joint_damping
    kp_ratio = kp / data.default_joint_stiffness
    kd_ratio = kd / data.default_joint_damping
    lower, upper = term.cfg.gain_ratio_range
    at_kp_limit = (kp_ratio <= lower + 1e-6) | (kp_ratio >= upper - 1e-6)
    at_kd_limit = (kd_ratio <= lower + 1e-6) | (kd_ratio >= upper - 1e-6)
    # Implicit drives report an estimated request, not measured applied effort.
    at_effort_limit = data.computed_torque.abs() >= data.joint_effort_limits
    values = {
        "kp_mean": kp, "kd_mean": kd,
        "abs_kp_offset_mean": (kp - data.default_joint_stiffness).abs(),
        "abs_kd_offset_mean": (kd - data.default_joint_damping).abs(),
        "kp_at_bound_fraction": at_kp_limit.float(), "kd_at_bound_fraction": at_kd_limit.float(),
        "estimated_effort_limit_fraction": at_effort_limit.float(),
    }
    env.extras["evaluation_control"] = {
        f"{group}/{key}": value[:, ids].mean(dim=1)
        for group, ids in term.diagnostic_groups.items() for key, value in values.items()
    }
    sensor = env.scene.sensors["contact_forces"]
    env.extras["evaluation_feet"] = sensor.data.current_contact_time[:, term.foot_ids] > 0
    env.extras["evaluation_landings"] = foot_landings(env)
    if getattr(env, "_capture_foot_trajectory", False):
        env.extras["evaluation_foot_pose"] = (
            data.body_link_pos_w[:, term.foot_body_ids].clone(),
            data.root_pos_w.clone(),
            data.heading_w.clone(),
        )
    vx = data.root_lin_vel_b[:, 0]
    env.extras["evaluation_vx"] = vx.clone()
    return torch.zeros_like(vx)


class GaitMetrics:
    """Secondary descriptors, accumulated only through each environment's first episode."""

    def __init__(self, count, device, dt):
        self.tracker = SupportTracker(count, device, dt)
        self.counts = torch.zeros((count, 5), dtype=torch.long, device=device)

        self.landings = torch.zeros((), dtype=torch.long, device=device)
        self.overtakes = torch.zeros_like(self.landings)
        self.overtake_distance = torch.zeros((), device=device)

    def update(self, contact, active, foot_landings=None):
        transition, switch, _ = self.tracker.update(contact, active)
        left, right = contact.unbind(dim=1)
        observations = torch.stack((transition, switch, left & ~right, right & ~left, ~(left | right)), dim=1)
        self.counts += observations & active[:, None]

        if foot_landings is not None:
            landed, lead = foot_landings
            landed = landed & active[:, None]
            overtook = landed & (lead > MIN_STEP_ADVANTAGE)
            self.landings += landed.sum()
            self.overtakes += overtook.sum()
            self.overtake_distance += torch.where(overtook, lead, 0.0).sum()

    def summary(self, valid_steps):
        transitions, switches, left, right, flight = self.counts.sum(0).tolist()
        # Average absolute per-robot imbalance so opposite limps cannot cancel.
        support = self.counts[:, 2:4]
        total = support.sum(dim=1)
        imbalance = (support[:, 0] - support[:, 1]).abs()[total > 0] / total[total > 0]
        landings, overtakes = self.landings.item(), self.overtakes.item()
        return {
            "eligible_landings": landings,
            "foot_overtake_rate": overtakes / landings if landings else None,
            "mean_overtake_lead_m": self.overtake_distance.item() / overtakes if overtakes else None,
            "support_transitions": transitions,
            "alternation_rate": switches / transitions if transitions else None,
            "left_single_support_fraction": left / valid_steps,
            "right_single_support_fraction": right / valid_steps,
            "mean_single_support_asymmetry": imbalance.mean().item() if imbalance.numel() else None,
            "flight_fraction": flight / valid_steps,
        }
