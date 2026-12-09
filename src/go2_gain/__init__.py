"""Unitree Go2 dual-actor task and learning components."""

TASK_ID = "MotionRL-Go2-Gain-Flat-v0"


def register_task():
    """Register the task after starting the simulator."""
    import gymnasium as gym

    if TASK_ID not in gym.registry:
        gym.register(
            id=TASK_ID,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": "go2_gain.env:Go2GainFlatEnvCfg"},
        )
