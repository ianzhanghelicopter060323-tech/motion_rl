"""Manager-based Go2 flat-ground task. Import after starting the Isaac Sim app."""

import torch

from isaaclab.managers import (
    ActionTermCfg, ObservationGroupCfg, ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm, SceneEntityCfg,
)
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity import mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg

from .action import JointGainAction, MeasuredDCMotor, joint_power, last_executed_action
from .rewards import effective_action_rate


ACTION_RATE_FUNCTIONS = {"effective": effective_action_rate, "raw": mdp.action_rate_l2}
PREVIOUS_ACTION_FUNCTIONS = {"raw": mdp.last_action, "executed": last_executed_action}


@configclass
class JointGainActionCfg(ActionTermCfg):
    class_type: type = JointGainAction
    asset_name: str = "robot"
    pos_scale: float = 0.25
    gain_scale: float = 0.5
    kp_range: tuple[float, float] = (1.0, 60.0)
    kd_range: tuple[float, float] = (0.05, 4.0)
    gain_rate_limit: tuple[float, float] | None = None


@configclass
class ActionsCfg:
    joint_gain: JointGainActionCfg = JointGainActionCfg()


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
class VelocityLabel(ObservationGroupCfg):
    velocity = ObsTerm(func=mdp.base_lin_vel)


@configclass
class ObservationsCfg:
    policy = PolicyObs()
    history = PolicyObs(history_length=5, flatten_history_dim=False, concatenate_dim=-1)
    critic = CriticObs()
    velocity_target = VelocityLabel()


def gain_rate(env):
    return env.action_manager.get_term("joint_gain").gain_change


def joint_tracking(env):
    term = env.action_manager.get_term("joint_gain")
    return torch.exp(-(term.q_ref - env.scene["robot"].data.joint_pos).square().sum(1))


def foot_clearance(env, asset_cfg, sensor_cfg, swing_height):
    # Go2 adaptation: use contact to select stance or swing target on the plane.
    sensor = env.scene.sensors[sensor_cfg.name]
    contact = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > 1.0
    height = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, 2]
    return (height - env.scene.env_origins[:, 2:3] - (~contact) * swing_height).square().sum(1)


@configclass
class RewardsCfg:
    track_xy = RewTerm(func=mdp.track_lin_vel_xy_exp, weight=3., params={"command_name": "base_velocity", "std": 0.5})
    track_yaw = RewTerm(func=mdp.track_ang_vel_z_exp, weight=1.5, params={"command_name": "base_velocity", "std": 0.5})
    lin_vel_z = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.)
    ang_vel_xy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    power = RewTerm(func=joint_power, weight=-0.0001)
    action_rate = RewTerm(func=effective_action_rate, weight=-0.01)
    height = RewTerm(func=mdp.base_height_l2, weight=-10., params={"target_height": 0.34})
    clearance = RewTerm(func=foot_clearance, weight=-0.4, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        "swing_height": 0.08,
    })
    tracking = RewTerm(func=joint_tracking, weight=0.25)
    gain_change = RewTerm(func=gain_rate, weight=-0.01)


@configclass
class Go2GainFlatEnvCfg(UnitreeGo2FlatEnvCfg):
    collect_gain_metrics: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.actions = ActionsCfg()
        self.observations = ObservationsCfg()
        self.rewards = RewardsCfg()
        self.scene.robot.actuators["base_legs"].class_type = MeasuredDCMotor
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 2.0)
        self.commands.base_velocity.debug_vis = False


def configure_action_rate(cfg, mode=None):
    """Override the reward when requested and report the mode stored in the config."""
    term = cfg.rewards.action_rate
    if mode is not None:
        term.func = ACTION_RATE_FUNCTIONS[mode]
    return next((name for name, func in ACTION_RATE_FUNCTIONS.items() if term.func is func), "custom")


def configure_previous_action(cfg, mode=None):
    """Use the same previous-action source for current, history, and critic inputs."""
    terms = [group.previous_action for group in (
        cfg.observations.policy, cfg.observations.history, cfg.observations.critic,
    )]
    if mode is not None:
        for term in terms:
            term.func = PREVIOUS_ACTION_FUNCTIONS[mode]
    return next((
        name for name, func in PREVIOUS_ACTION_FUNCTIONS.items()
        if all(term.func is func for term in terms)
    ), "custom")


def configure_evaluation(cfg, speed: float, duration_s: float):
    """Set a constant body-frame forward command for the full episode."""
    cfg.collect_gain_metrics = True
    cfg.episode_length_s = duration_s
    cmd = cfg.commands.base_velocity
    cmd.heading_command = False
    cmd.ranges.heading = None
    cmd.rel_heading_envs = 0.0
    cmd.rel_standing_envs = 0.0
    cmd.ranges.lin_vel_x = (speed, speed)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.resampling_time_range = (duration_s + 1.0, duration_s + 1.0)
    return cfg
