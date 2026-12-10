"""Train or resume the Go2 flat-ground dual-actor policy."""

import argparse
import math
import sys
import traceback
from importlib import metadata
from pathlib import Path

from gain_run import (
    ROOT, launch, make_env, new_directory, positive_float, positive_int, restore_configs,
    save_configs, save_json, simulation_arguments,
)


def nonnegative_float(text):
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return value


def training_parser(description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--num_envs", type=positive_int, help="Parallel environments (fresh run: 2048).")
    parser.add_argument("--seed", type=int, help="Environment and training seed (fresh run: 42).")
    parser.add_argument("--max_iterations", type=positive_int, default=3000, help="Total PPO updates, including completed updates.")
    parser.add_argument("--save_interval", type=positive_int, help="Checkpoint interval in PPO updates.")
    parser.add_argument("--log_dir", type=Path, help="Empty run directory (default: runs/go2_gain/<timestamp>).")
    parser.add_argument("--resume", type=Path, help="Checkpoint with its original sibling params/ directory.")
    parser.add_argument("--action-rate", choices=("effective", "raw"),
                        help="Action-rate reward (fresh: effective; resume: keep the saved reward).")
    parser.add_argument("--entropy-coef", type=nonnegative_float,
                        help="PPO entropy coefficient (fresh: 0; resume: keep the saved coefficient).")
    parser.add_argument("--previous-action", choices=("raw", "executed"),
                        help="Previous-action observation (fresh: executed; resume: keep the saved source).")
    gain_rate = parser.add_mutually_exclusive_group()
    gain_rate.add_argument("--gain-rate-limit", nargs=2, type=positive_float, metavar=("KP", "KD"),
                           help="Maximum absolute Kp and Kd change per joint per policy step.")
    gain_rate.add_argument("--no-gain-rate-limit", action="store_true",
                           help="Disable caps, including any saved in the resumed checkpoint.")
    simulation_arguments(parser)
    return parser


def train(args):
    from go2_gain import TASK_ID
    from go2_gain.env import Go2GainFlatEnvCfg, configure_action_rate, configure_previous_action
    from go2_gain.learning import GainRunner, runner_config

    if args.resume:
        args.resume = args.resume.expanduser().resolve()
        cfg, agent_cfg = restore_configs(args.resume)
    else:
        cfg, agent_cfg = Go2GainFlatEnvCfg(), runner_config()
        cfg.scene.num_envs, cfg.seed = 2048, 42
    if args.seed is not None:
        cfg.seed = args.seed
    if args.num_envs is not None:
        cfg.scene.num_envs = args.num_envs
    if args.save_interval is not None:
        agent_cfg["save_interval"] = args.save_interval
    if args.entropy_coef is not None:
        agent_cfg["algorithm"]["entropy_coef"] = args.entropy_coef
    if cfg.scene.num_envs * agent_cfg["num_steps_per_env"] < agent_cfg["algorithm"]["num_mini_batches"]:
        raise ValueError("Rollout batch must contain at least one sample per PPO minibatch.")
    cfg.sim.device = args.device
    action_rate = configure_action_rate(cfg, args.action_rate)
    previous_action = configure_previous_action(cfg, args.previous_action)
    joint_gain = cfg.actions.joint_gain
    if args.gain_rate_limit is not None:
        joint_gain.gain_rate_limit = tuple(args.gain_rate_limit)
    elif args.no_gain_rate_limit:
        joint_gain.gain_rate_limit = None
    run = new_directory(args.log_dir, ROOT / "runs" / "go2_gain")
    cfg.log_dir = str(run)
    print(f"Training output: {run}", flush=True)
    versions = {}
    for name in ("isaaclab", "isaacsim", "rsl-rl-lib", "torch"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    save_configs(run, cfg, agent_cfg)
    save_json(run / "run.json", {
        "task": TASK_ID, "argv": sys.argv, "versions": versions, "seed": cfg.seed,
        "num_envs": cfg.scene.num_envs, "max_iterations": args.max_iterations,
        "action_rate": action_rate,
        "previous_action": previous_action,
        "gain_rate_limit": joint_gain.gain_rate_limit,
        "entropy_coef": agent_cfg["algorithm"]["entropy_coef"],
        "resume": str(args.resume) if args.resume else None,
    })
    env = make_env(cfg)
    try:
        runner = GainRunner(env, agent_cfg, log_dir=str(run), device=args.device)
        if args.resume:
            runner.load(str(args.resume), load_optimizer=True, map_location=args.device)
            # RSL-RL 3.0.1 saves the zero-based index of the last completed update.
            runner.current_learning_iteration += 1
        remaining = args.max_iterations - runner.current_learning_iteration
        if remaining < 1:
            raise ValueError("The checkpoint already reached --max_iterations. Supply a larger total.")
        runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=True)
    finally:
        env.close()


def run(args):
    launcher = launch(args)
    try:
        train(args)
    except Exception:
        # Kit can exit the process during app.close(), hiding the exception and status.
        traceback.print_exc()
        sys.stderr.flush()
        sys.exit(1)
    else:
        launcher.app.close()


if __name__ == "__main__":
    run(training_parser().parse_args())
