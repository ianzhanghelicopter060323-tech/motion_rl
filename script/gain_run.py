"""Shared simulator launch, artifact I/O and task construction for the two CLIs."""

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return value


def simulation_arguments(parser):
    parser.add_argument("--headless", action="store_true", help="Run without a simulator window.")
    parser.add_argument("--device", default="cuda:0", help="Simulator and policy device (default: cuda:0).")


def launch(args):
    from isaaclab.app import AppLauncher

    return AppLauncher(headless=args.headless, device=args.device)


def new_directory(path, default_parent):
    target = path or default_parent / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    target = target.expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise ValueError(f"Output directory must be empty: {target}")
    return target


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def restore_configs(checkpoint):
    # Restore the pre-construction task config, including callables, asset types and
    # tuple/slice selectors. Isaac Lab's YAML dump is provided for human inspection.
    import cloudpickle

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    params = checkpoint.parent / "params"
    with (params / "env.pkl").open("rb") as source:
        cfg = cloudpickle.load(source)
    return cfg, json.loads((params / "agent.json").read_text(encoding="utf-8"))


def save_configs(directory, cfg, agent_cfg):
    import cloudpickle
    from isaaclab.utils.io import dump_yaml

    params = directory / "params"
    params.mkdir()
    with (params / "env.pkl").open("wb") as output:
        cloudpickle.dump(cfg, output)
    dump_yaml(str(params / "env.yaml"), cfg)
    save_json(params / "agent.json", agent_cfg)


def make_env(cfg, render_mode=None):
    import gymnasium as gym
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from go2_gain import TASK_ID, register_task

    register_task()
    base = gym.make(TASK_ID, cfg=cfg, render_mode=render_mode)
    try:
        return RslRlVecEnvWrapper(base)
    except BaseException:
        base.close()
        raise
