"""G1 flat walking with native position drives and variable lower-limb gains."""

import re

import torch
from isaaclab.managers import ActionTerm, ActionTermCfg, ObservationGroupCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm, RewardTermCfg as RewTerm
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity import mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg


class G1JointGainAction(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.learn_gains = getattr(cfg, "learn_gains", True)
        self.position_dim = self._asset.num_joints
        self.joint_ids = [
            index for index, name in enumerate(self._asset.joint_names)
            if re.fullmatch(r"(left|right)_(hip_(yaw|roll|pitch)|knee|ankle_(pitch|roll))_joint", name)
        ]
        self.gain_joints = len(self.joint_ids)
        if self.gain_joints != 12:
            raise ValueError(f"Expected 12 G1 lower-limb joints, found {self.gain_joints}")
        data = self._asset.data
        self.base_kp = data.default_joint_stiffness[:, self.joint_ids].clone()
        self.base_kd = data.default_joint_damping[:, self.joint_ids].clone()
        self.kp, self.kd = self.base_kp.clone(), self.base_kd.clone()
        self.q_ref = data.default_joint_pos.clone()
        self._raw = torch.zeros((self.num_envs, self.action_dim), device=self.device)
        # Keep position and gain observations aligned across the two controls.
        self._executed = torch.zeros((self.num_envs, self.position_dim + 2 * self.gain_joints),
                                     device=self.device)
        self.action_change = torch.zeros(self.num_envs, device=self.device)
        self.gain_change = torch.zeros_like(self.action_change)
        self.actuator_groups = []
        if not self.learn_gains:
            return
        gain_indices = {self._asset.joint_names[joint]: i for i, joint in enumerate(self.joint_ids)}
        for actuator in self._asset.actuators.values():
            local = [i for i, name in enumerate(actuator.joint_names) if name in gain_indices]
            if local:
                indices = [gain_indices[actuator.joint_names[i]] for i in local]
                if not actuator.is_implicit_model:
                    raise ValueError("G1 variable gains require native implicit drives")
                self.actuator_groups.append((actuator, local, indices))
        if sum(len(local) for _, local, _ in self.actuator_groups) != self.gain_joints:
            raise ValueError("Expected exactly one actuator per controlled G1 gain joint")

    @property
    def action_dim(self):
        return self.position_dim + (2 * self.gain_joints if self.learn_gains else 0)

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        if not self.learn_gains:
            return self.q_ref
        return torch.cat((self.q_ref, self.kp, self.kd), dim=-1)

    @property
    def executed_actions(self):
        return self._executed

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw[ids] = 0
        self._executed[ids] = 0
        self.q_ref[ids] = self._asset.data.default_joint_pos[ids]
        self.kp[ids] = self.base_kp[ids]
        self.kd[ids] = self.base_kd[ids]
        self.action_change[ids] = 0
        self.gain_change[ids] = 0

    def process_actions(self, actions):
        self._raw.copy_(actions)
        position = actions[:, :self.position_dim]
        cfg = self.cfg
        data = self._asset.data
        low, high = data.soft_joint_pos_limits.unbind(-1)
        q_ref = (data.default_joint_pos + cfg.position_scale * position).clamp(low, high)
        self.q_ref.copy_(q_ref)
        if self.learn_gains:
            a_kp, a_kd = actions[:, self.position_dim:].split(self.gain_joints, dim=-1)
            self._update_gains(a_kp, a_kd)
        executed = torch.cat(((q_ref - data.default_joint_pos) / cfg.position_scale,
                              (self.kp - self.base_kp) / cfg.gain_scale,
                              (self.kd - self.base_kd) / cfg.gain_scale), dim=-1)
        self.action_change.copy_((executed - self._executed).square().sum(-1))
        self._executed.copy_(executed)

    def _update_gains(self, a_kp, a_kd):
        cfg = self.cfg
        lower, upper = cfg.gain_ratio_range
        kp = (self.base_kp + cfg.gain_scale * a_kp).clamp(lower * self.base_kp, upper * self.base_kp)
        kd = (self.base_kd + cfg.gain_scale * a_kd).clamp(lower * self.base_kd, upper * self.base_kd)
        kp = kp.clamp(self.kp - cfg.kp_step, self.kp + cfg.kp_step)
        kd = kd.clamp(self.kd - cfg.kd_step, self.kd + cfg.kd_step)
        self.gain_change.copy_(((kp - self.kp).square() + (kd - self.kd).square()).sum(-1))
        self.kp.copy_(kp)
        self.kd.copy_(kd)

        # PhysX uses its drive buffers. Isaac Lab uses the actuator buffers
        # separately when approximating effort for the official torque reward.
        self._asset.write_joint_stiffness_to_sim(self.kp, joint_ids=self.joint_ids)
        self._asset.write_joint_damping_to_sim(self.kd, joint_ids=self.joint_ids)
        for actuator, local, indices in self.actuator_groups:
            actuator.stiffness[:, local] = self.kp[:, indices]
            actuator.damping[:, local] = self.kd[:, indices]

    def apply_actions(self):
        self._asset.set_joint_position_target(self.q_ref)


def last_executed_action(env):
    return env.action_manager.get_term("joint_gain").executed_actions


def action_change(env):
    return env.action_manager.get_term("joint_gain").action_change


def gain_change(env):
    return env.action_manager.get_term("joint_gain").gain_change


@configclass
class G1JointGainActionCfg(ActionTermCfg):
    class_type: type = G1JointGainAction
    asset_name: str = "robot"
    learn_gains: bool = True
    position_scale: float = 0.5
    gain_scale: float = 0.5
    gain_ratio_range: tuple[float, float] = (0.5, 1.5)
    kp_step: float = 1.0
    kd_step: float = 0.1


@configclass
class ActionsCfg:
    joint_gain: G1JointGainActionCfg = G1JointGainActionCfg()


@configclass
class PolicyObs(ObservationGroupCfg):
    ang_vel = ObsTerm(func=mdp.base_ang_vel)
    gravity = ObsTerm(func=mdp.projected_gravity)
    command = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    q = ObsTerm(func=mdp.joint_pos_rel)
    dq = ObsTerm(func=mdp.joint_vel_rel)
    previous_action = ObsTerm(func=last_executed_action)


@configclass
class CriticObs(PolicyObs):
    true_velocity = ObsTerm(func=mdp.base_lin_vel)


@configclass
class VelocityTarget(ObservationGroupCfg):
    velocity = ObsTerm(func=mdp.base_lin_vel)


@configclass
class ObservationsCfg:
    policy = PolicyObs()
    history = PolicyObs(history_length=5, flatten_history_dim=False, concatenate_dim=-1)
    critic = CriticObs()
    velocity_target = VelocityTarget()


@configclass
class G1GainFlatEnvCfg(G1FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.actions = ActionsCfg()
        self.observations = ObservationsCfg()
        self.rewards.action_rate_l2.func = action_change
        self.rewards.gain_change = RewTerm(func=gain_change, weight=-0.01)
        self.commands.base_velocity.debug_vis = False
