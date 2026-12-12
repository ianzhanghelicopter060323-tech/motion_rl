"""Command distribution and step-wise phase state for the joint motion task."""

import torch


COMMAND_CLASSES = ("stand", "walk_05", "walk_10", "walk_20", "walk_random", "turn", "arc")
# Randomize the starting slot independently per episode. Over the cycle these
# are the specified sampling proportions, including stop/walk/stop and fast/slow.
COMMAND_CYCLE = (0, 1, 0, 5, 3, 2, 4, 6, 4, 1, 5, 4, 3, 2, 6, 4, 0, 3, 4, 6)


def sample_commands(categories, draws):
    forward, turn_size, turn_sign = draws.unbind(-1)
    fixed = draws.new_tensor([0.0, 0.5, 1.0, 2.0, 0.0, 0.0, 0.0])
    vx = fixed[categories]
    vx = torch.where(categories == 4, 2 * forward, vx)
    vx = torch.where(categories == 6, 0.25 + 1.75 * forward, vx)
    yaw_limit = 1.0 - 0.3 * vx
    yaw = (0.25 + (yaw_limit - 0.25) * turn_size) * torch.where(turn_sign < 0.5, -1, 1)
    yaw = torch.where((categories == 5) | (categories == 6), yaw, 0.0)
    return torch.stack((vx, torch.zeros_like(vx), yaw), dim=-1)


def smoothstep(value):
    x = value.clamp(0.0, 1.0)
    return x.square() * (3 - 2 * x)


def motion_gate(command):
    magnitude = torch.maximum(command[:, :2].norm(dim=1), command[:, 2].abs())
    return smoothstep((magnitude - 0.05) / 0.20)


def phase_period(command, mode, turn_period):
    translation = command[:, :2].norm(dim=1)
    if mode == "fixed":
        return torch.full_like(translation, 0.8)
    walking = 1.2 - 0.4 * (translation / 2).clamp(0, 1)
    yaw = command[:, 2].abs().clamp(0, 1)
    turning = turn_period[0] + (turn_period[1] - turn_period[0]) * yaw
    return torch.where(translation > 0.05, walking, turning)


class MotionPhase:
    def __init__(self, reference):
        self.phase = torch.zeros_like(reference)
        self.gate = torch.zeros_like(reference)
        self.tick = None

    def advance(self, tick, command, dt, mode, turn_period):
        if self.tick != tick:
            gate = motion_gate(command)
            self.phase = (self.phase + dt * gate / phase_period(command, mode, turn_period)).remainder(1)
            # Leave time to put the swing foot down when a zero command arrives.
            self.gate = torch.maximum(gate, (self.gate - dt / 0.30).clamp_min(0))
            self.tick = tick

    def reset(self, mask):
        self.phase.masked_fill_(mask, 0.0)
        self.gate.masked_fill_(mask, 0.0)
