"""Rewards for the Go2 joint position and gain policy."""


def effective_action_rate(env):
    """Measure changes in executed setpoints in the original action units."""
    term = env.action_manager.get_term("joint_gain")
    previous_pos, previous_kp, previous_kd = term.compute_setpoints(env.action_manager.prev_action)
    pos_delta = (term.q_ref - previous_pos) / term.cfg.pos_scale
    kp_delta = (term.kp - previous_kp) / term.cfg.gain_scale
    kd_delta = (term.kd - previous_kd) / term.cfg.gain_scale
    return (pos_delta.square() + kp_delta.square() + kd_delta.square()).sum(dim=-1)
