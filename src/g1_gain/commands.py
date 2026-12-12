"""Isaac Lab adapter for the joint motion command distribution."""

import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand

from .motion import COMMAND_CYCLE, sample_commands


class JointVelocityCommand(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.cycle = torch.tensor(COMMAND_CYCLE, device=self.device)
        self.slot = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.category = self.slot.clone()
        self.switches = self.slot.clone()

    def _resample_command(self, env_ids):
        old = self.category[env_ids]
        first = self.command_counter[env_ids] == 0
        random_start = torch.randint(len(COMMAND_CYCLE), old.shape, device=self.device)
        self.slot[env_ids] = torch.where(first, random_start, (self.slot[env_ids] + 1) % len(COMMAND_CYCLE))
        category = self.cycle[self.slot[env_ids]]
        self.category[env_ids] = category
        self.switches[env_ids] += (~first & (old != category)).long()
        self.vel_command_b[env_ids] = sample_commands(category, torch.rand((len(env_ids), 3), device=self.device))
