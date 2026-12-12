"""Rewards for the Go2 joint position and gain policy."""


def effective_action_rate(env):
    """Measure changes in executed setpoints in the original action units."""
    return env.action_manager.get_term("joint_gain").executed_action_change
