"""Foot placement and phase rewards for the G1 flat-ground experiments."""

import math

import torch

from .motion import MotionPhase, motion_gate, smoothstep

MIN_WALK_SPEED = 0.1
MIN_SWING_TIME = 0.08
MIN_STEP_ADVANTAGE = 0.05
TARGET_STEP_ADVANTAGE = 0.20
CLEARANCE_TARGET = 0.05
PHASE_PERIOD = 0.8
STANCE_FRACTION = 0.55


def foot_state(env):
    term = env.action_manager.get_term("joint_gain")
    robot = env.scene["robot"].data
    sensor = env.scene.sensors["contact_forces"]
    command = env.command_manager.get_command("base_velocity")[:, :2]
    speed = command.norm(dim=1)
    contact = sensor.data.current_contact_time[:, term.foot_ids] > 0
    position = robot.body_link_pos_w[:, term.foot_body_ids]
    return term, sensor, robot.heading_w, position, contact, command, speed


def landing_progress(position, heading, command, speed, contact, touchdown, last_air_time):
    """Measure each landing foot's lead along the yaw-frame velocity command."""
    c, s = heading.cos(), heading.sin()
    vx, vy = command.unbind(dim=1)
    direction = torch.stack((c * vx - s * vy, s * vx + c * vy), dim=1)
    separation = position[:, 0, :2] - position[:, 1, :2]
    left_lead = (separation * direction).sum(dim=1) / speed.clamp_min(MIN_WALK_SPEED)
    lead = torch.stack((left_lead, -left_lead), dim=1)
    # The other foot must already be planted, so a two-foot landing does not count.
    landing = touchdown & (last_air_time >= MIN_SWING_TIME)
    landing &= contact.flip((1,)) & ~touchdown.flip((1,)) & (speed[:, None] > MIN_WALK_SPEED)
    return landing, lead


def foot_landings(env):
    term, sensor, heading, position, contact, command, speed = foot_state(env)
    touchdown = sensor.compute_first_contact(env.step_dt)[:, term.foot_ids]
    air_time = sensor.data.last_air_time[:, term.foot_ids]
    return landing_progress(position, heading, command, speed, contact, touchdown, air_time)


def foot_progression(env):
    landing, lead = foot_landings(env)
    score = ((lead - MIN_STEP_ADVANTAGE) / (TARGET_STEP_ADVANTAGE - MIN_STEP_ADVANTAGE)).clamp(0, 1)
    value = (landing * score).sum(dim=1) / env.step_dt
    if getattr(env.cfg, "joint_motion", None):
        command = env.command_manager.get_command("base_velocity")
        value = value * smoothstep(command[:, 0] / 0.25) * (1 - 0.7 * command[:, 2].abs().clamp(max=1))
    return value


def motion_phase_state(env):
    if not hasattr(env, "g1_motion_phase"):
        env.g1_motion_phase = MotionPhase(env.episode_length_buf.float())
    return env.g1_motion_phase


def update_motion_phase(env):
    state = motion_phase_state(env)
    cfg = env.cfg.joint_motion
    command = env.command_manager.get_command("base_velocity")
    state.advance(env.common_step_counter, command, env.step_dt, cfg["phase_mode"], cfg["turn_period_s"])
    return state


def swing_clearance_error(env, target_height=CLEARANCE_TARGET):
    term, sensor, _, position, contact, _, speed = foot_state(env)
    swing = ~contact & contact.flip((1,))
    gate = update_motion_phase(env).gate if getattr(env.cfg, "joint_motion", None) else speed > MIN_WALK_SPEED
    elapsed = sensor.data.current_air_time[:, term.foot_ids]
    # Use the planted ankle as the height reference on flat ground.
    relative_z = position[..., 2] - position.flip((1,))[..., 2]
    target = target_height * (elapsed / 0.15).clamp(max=1)
    return gate * (swing * (relative_z - target).square()).sum(dim=1)


def gait_phase(env):
    if getattr(getattr(env, "cfg", None), "joint_motion", None):
        state = motion_phase_state(env)
        state.reset(env.episode_length_buf == 0)
        return state.phase
    return (env.episode_length_buf * (env.step_dt / PHASE_PERIOD)).remainder(1.0)


def phase_observation(env):
    angle = math.tau * gait_phase(env)
    return torch.stack((angle.sin(), angle.cos()), dim=1)


def phase_contact_match(env, sum_feet=False):
    _, _, _, _, contact, _, speed = foot_state(env)
    state = update_motion_phase(env) if getattr(env.cfg, "joint_motion", None) else None
    phase = state.phase if state else gait_phase(env)
    leg_phase = torch.stack((phase, (phase + 0.5).remainder(1.0)), dim=1)
    expected_contact = leg_phase < STANCE_FRACTION
    matches = (contact == expected_contact).float()
    score = matches.sum(dim=1) if sum_feet else matches.mean(dim=1)
    return score * (state.gate if state else speed > MIN_WALK_SPEED)


def standing_quality(env):
    _, _, _, _, contact, _, _ = foot_state(env)
    command = env.command_manager.get_command("base_velocity")
    robot = env.scene["robot"].data
    weight = (1 - motion_gate(command)) * (1 - update_motion_phase(env).gate)
    drift = robot.root_lin_vel_b[:, :2].square().sum(dim=1) + robot.root_ang_vel_w[:, 2].square()
    quiet = (-5 * drift - 0.05 * robot.joint_vel.square().mean(dim=1)).exp()
    return weight * contact.all(dim=1) * quiet
