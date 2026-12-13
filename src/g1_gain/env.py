"""G1 flat walking with native position drives and variable gains."""

from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg as ObsTerm, RewardTermCfg as RewTerm
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity import mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg

from .action import ActionsCfg, last_executed_action
from .gait import (
    foot_progression, phase_contact_match, phase_observation, refinement_clearance_error,
    refinement_frequency, refinement_length, standing_quality, swing_clearance_error,
)
from .rewards import DEFAULT_ALTERNATION_WEIGHT, action_change, feet_alternation, gain_change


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


def configure_alternation(cfg, weight=None):
    """Apply to restored configs too, including checkpoints predating this reward."""
    if weight is None:
        saved = getattr(cfg.rewards, "feet_alternation", None)
        action = cfg.actions.joint_gain
        if saved is not None:
            return saved.weight
        weight = DEFAULT_ALTERNATION_WEIGHT if action.learn_gains and not action.full_gain_observation else 0.0
    cfg.rewards.feet_alternation = RewTerm(func=feet_alternation, weight=weight)
    return weight

def configure_gait(cfg, mode, foot_progression_weight=None):
    """Apply the chosen gait experiment to a fresh task configuration."""
    cfg.gait = mode
    phase = mode == "phase"
    if foot_progression_weight is None:
        foot_progression_weight = 0.0 if phase else 0.06
    clearance = 0.08 if phase else 0.05
    cfg.rewards.foot_progression = RewTerm(func=foot_progression, weight=foot_progression_weight)
    cfg.rewards.swing_clearance_error = RewTerm(
        func=swing_clearance_error, weight=-20.0, params={"target_height": clearance},
    )
    if phase:
        cfg.rewards.phase_contact_match = RewTerm(
            func=phase_contact_match, weight=0.18, params={"sum_feet": True},
        )
        for group in (cfg.observations.policy, cfg.observations.history, cfg.observations.critic):
            group.gait_phase = ObsTerm(func=phase_observation)


def configure_joint_motion(cfg, phase_mode, normalization, progression_weight, turn_period):
    from .commands import JointVelocityCommand
    from .monitor import sample_training_motion

    configure_gait(cfg, "phase", progression_weight)
    cfg.joint_motion = {"phase_mode": phase_mode, "normalization": normalization, "turn_period_s": turn_period}
    command = cfg.commands.base_velocity
    command.class_type = JointVelocityCommand
    command.heading_command = False
    command.rel_heading_envs = command.rel_standing_envs = 0.0
    command.ranges.heading = None
    command.ranges.lin_vel_x = (0.0, 2.0)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (-1.0, 1.0)
    command.resampling_time_range = (3.0, 6.0)
    cfg.rewards.standing_quality = RewTerm(func=standing_quality, weight=0.20)
    cfg.rewards.motion_training_statistics = RewTerm(func=sample_training_motion, weight=1.0)


def configure_gait_refinement(cfg, options):
    cfg.gait_refinement = options
    cfg.rewards.refinement_frequency = RewTerm(func=refinement_frequency, weight=options["frequency_weight"])
    cfg.rewards.refinement_length = RewTerm(func=refinement_length, weight=options["length_weight"])
    cfg.rewards.swing_clearance_error = RewTerm(func=refinement_clearance_error, weight=-20.0)
