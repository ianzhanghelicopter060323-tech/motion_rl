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


# Speed, single-step length, reference landing interval, relative ankle-height band (SI).
REFINEMENT_TARGETS = (
    (0.5, 0.18, 0.360, 0.06, 0.08),
    (1.0, 0.25, 0.250, 0.07, 0.10),
    (1.5, 0.32, 0.213, 0.08, 0.12),
    (2.0, 0.38, 0.190, 0.08, 0.14),
)
REFINEMENT_DEFAULTS = {
    "frequency_weight": 0.10, "length_weight": 0.04, "length_sigma_m": 0.08,
    "interval_tolerance": 0.15, "min_air_s": 0.06, "confirm_contact_s": 0.04,
    "arc_interval_relaxation": 0.25, "arc_length_reduction": 0.5,
    "gate_start_m_s": 0.05, "gate_full_m_s": 0.25, "restart_ramp_s": 0.15,
    "history_timeout_s": 1.5,
}


def refinement_targets(speed, table):
    slot = ((speed - 0.5) / 0.5).clamp(0, len(table) - 1)
    lower = slot.long().clamp(max=len(table) - 2)
    return torch.lerp(table[lower, 1:], table[lower + 1, 1:], (slot - lower)[:, None]).unbind(1)


class RefinementLandings:
    def __init__(self, position, config):
        self.cfg = config
        self.table = position.new_tensor(REFINEMENT_TARGETS)
        self.tick = None
        self.clearance_tick = None
        feet = torch.zeros_like(position[..., 0])
        self.air_s = feet.clone()
        self.contact_s = feet.clone()
        self.pending = feet.bool()
        self.touchdown_xy = position[..., :2].clone()
        self.touchdown_heading = feet.clone()
        self.last_side = torch.full_like(feet[:, 0], -1, dtype=torch.long)
        self.last_xy = position[:, 0, :2].clone()
        self.interval = feet[:, 0].clone()
        self.walk_s = self.interval.clone()
        self.clearance_blend = self.interval.clone()
        self.target_speed = self.interval.clone()
        self.totals = position.new_zeros(5)

    def advance(self, tick, dt, position, heading, contact, command, reset):
        if self.tick == tick:
            return
        first = self.tick is None
        self.tick = tick
        cfg = self.cfg
        vx, _, yaw = command.unbind(1)
        gate = smoothstep((vx - cfg["gate_start_m_s"]) / (cfg["gate_full_m_s"] - cfg["gate_start_m_s"]))
        transition = min(dt / cfg["restart_ramp_s"], 1.0)
        self.clearance_blend += (gate - self.clearance_blend).clamp(-transition, transition)
        self.clearance_blend.masked_fill_(reset, 0)
        if first:
            self.target_speed.copy_(vx)
        self.target_speed = torch.where(reset, vx, torch.lerp(self.target_speed, vx, transition))
        active = (gate > 0) & ~reset
        self.walk_s = torch.where(active, self.walk_s + dt, 0)
        gate = gate * smoothstep(self.walk_s / cfg["restart_ramp_s"])
        self.interval = torch.where(active, self.interval + dt, 0)
        self.last_side.masked_fill_(~active | (self.interval > cfg["history_timeout_s"]), -1)

        airborne = active[:, None] & ~contact
        grounded = active[:, None] & contact
        touchdown = grounded & (self.air_s + 1e-6 >= cfg["min_air_s"])
        self.air_s = torch.where(airborne, self.air_s + dt, 0)
        self.contact_s = torch.where(grounded, self.contact_s + dt, 0)
        self.touchdown_xy = torch.where(touchdown[..., None], position[..., :2], self.touchdown_xy)
        self.touchdown_heading = torch.where(touchdown, heading[:, None], self.touchdown_heading)
        self.pending = (self.pending | touchdown) & grounded
        # Two pending touchdowns make the order ambiguous, including after flight.
        simultaneous = self.pending.all(dim=1)
        self.last_side.masked_fill_(simultaneous, -1)
        self.pending &= ~simultaneous[:, None]
        confirmed = self.pending & (self.contact_s + 1e-6 >= cfg["confirm_contact_s"])
        self.pending &= ~confirmed

        side = confirmed[:, 1].long()
        alternating = confirmed.any(dim=1) & (side != self.last_side)
        valid = alternating & (self.last_side >= 0)
        xy = torch.where(confirmed[:, 1, None], self.touchdown_xy[:, 1], self.touchdown_xy[:, 0])
        angle = torch.where(confirmed[:, 1], self.touchdown_heading[:, 1], self.touchdown_heading[:, 0])
        delta = xy - self.last_xy
        length = delta[:, 0] * angle.cos() + delta[:, 1] * angle.sin()
        length_target, period, self.low, self.high = refinement_targets(self.target_speed, self.table)
        turn = yaw.abs().clamp(max=1)
        minimum = period * (1 - cfg["interval_tolerance"]) * (1 - cfg["arc_interval_relaxation"] * turn)
        self.frequency = -gate * valid * ((minimum - self.interval) / minimum).clamp_min(0).square()
        # An early landing pays a penalty and resets the interval without earning
        # a length bonus. Repeated contact on the same foot earns neither term.
        payable = valid & (self.interval + 1e-6 >= minimum)
        match = (-0.5 * ((length - length_target) / cfg["length_sigma_m"]).square()).exp()
        self.length = gate * payable * (1 - cfg["arc_length_reduction"] * turn) * match
        self.last_side = torch.where(alternating, side, self.last_side)
        self.last_xy = torch.where(alternating[:, None], xy, self.last_xy)
        self.interval.masked_fill_(alternating, 0)
        self.totals[:2] += torch.stack((valid.sum(), payable.sum()))
        self.totals[2:4] += torch.stack((self.frequency.sum() * cfg["frequency_weight"],
                                        self.length.sum() * cfg["length_weight"]))


def refinement_state(env, feet=None):
    term, sensor, heading, position, contact, _, _ = feet if feet is not None else foot_state(env)
    if not hasattr(env, "g1_refinement"):
        env.g1_refinement = RefinementLandings(position, env.cfg.gait_refinement)
    state = env.g1_refinement
    command = env.command_manager.get_command("base_velocity")
    state.advance(env.common_step_counter, env.step_dt, position, heading, contact, command, env.episode_length_buf <= 1)
    return state


def refinement_frequency(env):
    # RewardManager multiplies each term by the control timestep.
    return refinement_state(env).frequency / env.step_dt


def refinement_length(env):
    return refinement_state(env).length / env.step_dt


def refinement_clearance_error(env):
    feet = foot_state(env)
    term, sensor, _, position, contact, _, _ = feet
    state = refinement_state(env, feet)
    relative_z = position[..., 2] - position.flip((1,))[..., 2]
    swing = ~contact & contact.flip((1,))
    ramp = (sensor.data.current_air_time[:, term.foot_ids] / 0.15).clamp(max=1)
    interval_error = (state.low[:, None] * ramp - relative_z).clamp_min(0).square()
    interval_error += (relative_z - state.high[:, None] * ramp).clamp_min(0).square()
    point_error = (relative_z - 0.08 * ramp).square()
    command = env.command_manager.get_command("base_velocity")
    # After forward motion ends, let the last swing finish while the clearance
    # blend and phase gate decay. Landing history is cleared immediately.
    walking = smoothstep(state.clearance_blend)
    turning = (command[:, 2].abs() > 0.05).to(walking.dtype)
    gate = update_motion_phase(env).gate
    error = walking[:, None] * interval_error + ((1 - walking) * turning)[:, None] * point_error
    result = gate * (swing * error).sum(dim=1)
    if state.clearance_tick != state.tick:
        state.totals[4] += -20.0 * env.step_dt * result.sum()
        state.clearance_tick = state.tick
    return result
