"""Explicit Go2 gain control and synchronized substep measurements."""

import torch

from isaaclab.actuators import DCMotor
from isaaclab.managers import ActionTerm

from .control import joint_setpoints


class MeasuredDCMotor(DCMotor):
    """Accumulate mechanical work statistics using the velocity passed to the motor."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.power_sum = torch.zeros_like(self.computed_effort[:, 0])
        self.abs_torque_sum = torch.zeros_like(self.power_sum)
        self.substeps = 0

    def begin_step(self):
        self.power_sum.zero_()
        self.abs_torque_sum.zero_()
        self.substeps = 0

    def compute(self, control_action, joint_pos, joint_vel):
        result = super().compute(control_action, joint_pos, joint_vel)
        self.power_sum.add_((self.applied_effort * joint_vel).abs().mean(dim=1))
        self.abs_torque_sum.add_(self.applied_effort.abs().mean(dim=1))
        self.substeps += 1
        return result


class JointGainAction(ActionTerm):
    """Joint targets, P offsets and D offsets in articulation joint order."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.motor = self._asset.actuators["base_legs"]
        if not isinstance(self.motor, MeasuredDCMotor) or self.motor.joint_names != self._asset.joint_names:
            raise ValueError("Expected one measured Go2 leg motor in articulation joint order.")
        if self._asset.num_joints != 12:
            raise ValueError("Go2 joint gain policy requires 12 controlled joints.")
        self._base_kp = self.motor.stiffness.clone()
        self._base_kd = self.motor.damping.clone()
        self._raw = torch.zeros((self.num_envs, self.action_dim), device=self.device)
        self._processed = torch.empty_like(self._raw)
        self.q_ref, self.kp, self.kd = self._processed.chunk(3, dim=-1)
        self.gain_change = torch.zeros(self.num_envs, device=self.device)
        self.executed_action_change = torch.zeros_like(self.gain_change)
        self.reset()

    @property
    def action_dim(self):
        return 36

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        return self._processed

    @property
    def executed_actions(self):
        """Express the last applied setpoints in the actor's action units."""
        return torch.cat((
            (self.q_ref - self._asset.data.default_joint_pos) / self.cfg.pos_scale,
            (self.kp - self._base_kp) / self.cfg.gain_scale,
            (self.kd - self._base_kd) / self.cfg.gain_scale,
        ), dim=-1)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw[ids] = 0
        self.q_ref[ids] = self._asset.data.default_joint_pos[ids]
        self.kp[ids] = self._base_kp[ids]
        self.kd[ids] = self._base_kd[ids]
        self.motor.stiffness[ids] = self.kp[ids]
        self.motor.damping[ids] = self.kd[ids]
        self.gain_change[ids] = 0
        self.executed_action_change[ids] = 0

    def compute_setpoints(self, actions):
        q_ref, kp, kd = joint_setpoints(
            actions, self._asset.data.default_joint_pos, self._base_kp, self._base_kd,
            self.cfg.pos_scale, self.cfg.gain_scale, self.cfg.kp_range, self.cfg.kd_range,
        )
        q_lower, q_upper = self._asset.data.soft_joint_pos_limits.unbind(dim=-1)
        return q_ref.clamp(min=q_lower, max=q_upper), kp, kd

    def process_actions(self, actions):
        self._raw.copy_(actions)
        q_ref, kp, kd = self.compute_setpoints(actions)
        limit = getattr(self.cfg, "gain_rate_limit", None)
        if limit is not None:
            kp_step, kd_step = limit
            kp = kp.clamp(min=self.kp - kp_step, max=self.kp + kp_step)
            kd = kd.clamp(min=self.kd - kd_step, max=self.kd + kd_step)
        kp_delta = kp - self.kp
        kd_delta = kd - self.kd
        self.gain_change.copy_((kp_delta.square() + kd_delta.square()).sum(1))
        self.executed_action_change.copy_((
            ((q_ref - self.q_ref) / self.cfg.pos_scale).square()
            + (kp_delta / self.cfg.gain_scale).square()
            + (kd_delta / self.cfg.gain_scale).square()
        ).sum(1))
        self.q_ref.copy_(q_ref)
        self.kp.copy_(kp)
        self.kd.copy_(kd)
        self.motor.stiffness.copy_(kp)
        self.motor.damping.copy_(kd)
        self.motor.begin_step()

    def apply_actions(self):
        self._asset.set_joint_position_target(self.q_ref)


def last_executed_action(env):
    return env.action_manager.get_term("joint_gain").executed_actions


def joint_power(env):
    # This reward is evaluated after all physics substeps and before automatic resets.
    term = env.action_manager.get_term("joint_gain")
    motor = term.motor
    power = motor.power_sum / motor.substeps
    if env.cfg.collect_gain_metrics:
        env.extras["gain_metrics"] = {
            "vx": env.scene["robot"].data.root_lin_vel_b[:, 0].clone(),
            "command_x": env.command_manager.get_command("base_velocity")[:, 0].clone(),
            "mean_joint_power": power.clone(),
            "mean_abs_torque": motor.abs_torque_sum / motor.substeps,
            "q_ref": term.q_ref.clone(),
            "kp": term.kp.clone(),
            "kd": term.kd.clone(),
            "requested_torque": motor.computed_effort.clone(),
            "applied_torque": motor.applied_effort.clone(),
        }
    # Table I training cost sums absolute power over joints; Table IV reports per joint.
    return power * motor.num_joints
