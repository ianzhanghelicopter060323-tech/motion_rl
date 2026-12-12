"""G1 position targets and rate-limited implicit PD gains."""

import re

import torch
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from .rewards import SupportTracker


class G1JointGainAction(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        sensor = env.scene.sensors["contact_forces"]
        self.foot_ids = [sensor.body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
        self.foot_body_ids = [self._asset.body_names.index(sensor.body_names[i]) for i in self.foot_ids]
        self.support = SupportTracker(self.num_envs, self.device, env.step_dt)
        self.learn_gains = getattr(cfg, "learn_gains", True)
        self.full_gain_observation = getattr(cfg, "full_gain_observation", False)
        self.position_dim = self._asset.num_joints
        lower_ids = [
            index for index, name in enumerate(self._asset.joint_names)
            if re.fullmatch(r"(left|right)_(hip_(yaw|roll|pitch)|knee|ankle_(pitch|roll))_joint", name)
        ]
        if len(lower_ids) != 12:
            raise ValueError(f"Expected 12 G1 lower-limb joints, found {len(lower_ids)}")
        self.joint_ids = list(range(self.position_dim)) if getattr(cfg, "full_gain_scope", False) else lower_ids
        self.gain_joints = len(self.joint_ids)
        data = self._asset.data
        self.base_kp = data.default_joint_stiffness[:, self.joint_ids].clone()
        self.base_kd = data.default_joint_damping[:, self.joint_ids].clone()
        self.kp, self.kd = self.base_kp.clone(), self.base_kd.clone()
        self.q_ref = data.default_joint_pos.clone()
        self._raw = torch.zeros((self.num_envs, self.action_dim), device=self.device)
        self.gain_observation_dim = self.position_dim if self.full_gain_observation else self.gain_joints
        self._executed = torch.zeros((self.num_envs, self.position_dim + 2 * self.gain_observation_dim),
                                     device=self.device)
        self.observed_gain_ids = self.joint_ids if self.full_gain_observation else slice(None)
        self._next_executed = torch.zeros_like(self._executed)
        self.action_change = torch.zeros(self.num_envs, device=self.device)
        self.gain_change = torch.zeros_like(self.action_change)
        self.diagnostic_groups = {
            "hips_knees": [i for i in lower_ids if "_ankle_" not in self._asset.joint_names[i]],
            "ankles": [i for i in lower_ids if "_ankle_" in self._asset.joint_names[i]],
            "torso": self._asset.find_joints(r"torso_joint")[0],
            "shoulders_elbows": self._asset.find_joints(r".*_(shoulder|elbow)_.*")[0],
        }
        named_ids = {i for ids in self.diagnostic_groups.values() for i in ids}
        self.diagnostic_groups["fingers"] = sorted(set(range(self.position_dim)) - named_ids)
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
        self.support.reset(ids)
        self._raw[ids] = 0
        self._executed[ids] = 0
        self.q_ref[ids] = self._asset.data.default_joint_pos[ids]
        self.kp[ids] = self.base_kp[ids]
        self.kd[ids] = self.base_kd[ids]
        self.action_change[ids] = 0
        self.gain_change[ids] = 0
        if self.learn_gains and self.full_gain_observation:
            self._write_gains(None if isinstance(ids, slice) else ids)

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
        position_obs, kp_obs, kd_obs = self._next_executed.split(
            (self.position_dim, self.gain_observation_dim, self.gain_observation_dim), dim=-1,
        )
        position_obs.copy_((q_ref - data.default_joint_pos) / cfg.position_scale)
        kp_obs[:, self.observed_gain_ids] = (self.kp - self.base_kp) / cfg.gain_scale
        kd_obs[:, self.observed_gain_ids] = (self.kd - self.base_kd) / cfg.gain_scale
        self.action_change.copy_((self._next_executed - self._executed).square().sum(-1))
        self._executed.copy_(self._next_executed)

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
        self._write_gains()

    def _write_gains(self, env_ids=None):
        # PhysX uses its drive buffers. Isaac Lab uses the actuator buffers
        # separately when approximating effort for the official torque reward.
        rows = slice(None) if env_ids is None else env_ids
        self._asset.write_joint_stiffness_to_sim(self.kp[rows], joint_ids=self.joint_ids, env_ids=env_ids)
        self._asset.write_joint_damping_to_sim(self.kd[rows], joint_ids=self.joint_ids, env_ids=env_ids)
        rows = rows if env_ids is None else env_ids[:, None]
        for actuator, local, indices in self.actuator_groups:
            actuator.stiffness[rows, local] = self.kp[rows, indices]
            actuator.damping[rows, local] = self.kd[rows, indices]

    def apply_actions(self):
        self._asset.set_joint_position_target(self.q_ref)


def last_executed_action(env):
    return env.action_manager.get_term("joint_gain").executed_actions


@configclass
class G1JointGainActionCfg(ActionTermCfg):
    class_type: type = G1JointGainAction
    asset_name: str = "robot"
    learn_gains: bool = True
    full_gain_scope: bool = False
    full_gain_observation: bool = False
    position_scale: float = 0.5
    gain_scale: float = 0.5
    gain_ratio_range: tuple[float, float] = (0.5, 1.5)
    kp_step: float = 1.0
    kd_step: float = 0.1


@configclass
class ActionsCfg:
    joint_gain: G1JointGainActionCfg = G1JointGainActionCfg()
