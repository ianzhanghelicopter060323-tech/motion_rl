"""G1 reward signals. Support history is private to the reward and evaluation."""

import math

import torch

DEFAULT_ALTERNATION_WEIGHT = 0.02


def action_change(env):
    return env.action_manager.get_term("joint_gain").action_change


def gain_change(env):
    return env.action_manager.get_term("joint_gain").gain_change


class SupportTracker:
    """Confirm one event per continuous single stance, independently for each robot."""

    def __init__(self, count, device, dt):
        self.dt = dt
        self.min_steps = math.ceil(0.08 / dt)
        self.side = torch.zeros(count, dtype=torch.long, device=device)
        self.steps = torch.zeros_like(self.side)
        self.previous = torch.zeros_like(self.side)
        self.duration = torch.zeros(count, device=device)
        self.episode_bonus = torch.zeros_like(self.duration)
        self.completed_bonus = self.duration.new_empty(0)

    def reset(self, ids=None):
        if ids is None:
            ids = slice(None)
        # Match the last 100 completed episodes used by RSL-RL 3.0.1 for Train/mean_reward.
        self.completed_bonus = torch.cat((self.completed_bonus, self.episode_bonus[ids]))[-100:]
        self.episode_bonus[ids] = 0
        self.side[ids] = 0
        self.steps[ids] = 0
        self.previous[ids] = 0
        self.duration[ids] = 0

    def update(self, contact, moving):
        left, right = contact.unbind(dim=1)
        side = (left.long() - right.long()) * moving
        # Keep the last confirmed stance through double support. Flight breaks a walking sequence.
        valid = moving & (left | right)
        self.previous.masked_fill_(~valid, 0)
        self.steps = torch.where(side == self.side, self.steps + 1, 1)
        self.side = side
        confirmed = (side != 0) & (self.steps >= self.min_steps)
        onset = confirmed & (self.steps == self.min_steps)
        transition = onset & (self.previous != 0)
        alternate = transition & (side != self.previous)
        bonus = alternate.float() * (self.duration / 0.25).clamp(max=1.0)
        self.previous = torch.where(onset, side, self.previous)
        self.duration = torch.where(confirmed, self.steps * self.dt, self.duration)
        return transition, alternate, bonus


def feet_alternation(env):
    action = env.action_manager.get_term("joint_gain")
    sensor = env.scene.sensors["contact_forces"]
    contact = sensor.data.current_contact_time[:, action.foot_ids] > 0
    velocity = env.command_manager.get_command("base_velocity")[:, :2]
    moving = torch.linalg.vector_norm(velocity, dim=1) > 0.1
    _, _, bonus = action.support.update(contact, moving)
    action.support.episode_bonus.add_(bonus)
    # Isaac Lab multiplies every reward by step_dt. The weight here is per switch.
    return bonus / env.step_dt
