"""Train, shortlist and evaluate G1 zero-entropy gain-adaptation checkpoints."""

import argparse
import math
import re
import sys
import traceback
from importlib.metadata import version
from pathlib import Path
from statistics import median, quantiles

from g1_baseline import TASK, evaluate_speed, make_env
from gain_run import (
    ROOT, launch, new_directory, positive_float, positive_int, restore_configs, save_configs, save_json,
)

SPEEDS = (0.5, 1.0)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train")
    train.add_argument("--resume", type=Path, help="G1 gain or fixed-PD checkpoint alongside its params directory.")
    scope = train.add_mutually_exclusive_group()
    scope.add_argument("--fixed-pd", action="store_true", help="Use the legacy fixed-PD observation layout.")
    scope.add_argument("--gain-scope", choices=("fixed", "lower", "full"),
                       help="Start a matched comparison run with full gain observations.")
    train.add_argument("--max_iterations", type=positive_int, default=3000,
                       help="Total PPO updates including those completed in the checkpoint.")
    train.add_argument("--num_envs", type=positive_int)
    train.add_argument("--seed", type=int)
    shortlist = modes.add_parser("candidates")
    shortlist.add_argument("--run_dir", type=Path, required=True)
    review = modes.add_parser("evaluate")
    review.add_argument("--checkpoint", nargs="+", type=Path, required=True)
    review.add_argument("--max-rmse", nargs=2, type=positive_float, metavar=("AT_0.5", "AT_1.0"),
                        help="Per-speed acceptance thresholds in m/s, set before evaluation.")
    review.add_argument("--num_envs", type=positive_int, default=32)
    review.add_argument("--seed", type=int, default=42)
    for mode in (train, review):
        mode.add_argument("--device", default="cuda:0")
        mode.add_argument("--output_dir", type=Path)
        mode.set_defaults(headless=True)
    return parser.parse_args()


def train(args):
    from go2_gain.g1_env import G1GainFlatEnvCfg
    from go2_gain.learning import G1TrainingRunner, runner_config

    if args.resume:
        if args.gain_scope is not None:
            raise ValueError("Run --resume without --gain-scope to use the saved action and observation layout.")
        args.resume = args.resume.expanduser().resolve(strict=True)
        cfg, agent = restore_configs(args.resume)
        if type(cfg) is not G1GainFlatEnvCfg:
            raise ValueError("Resume requires a checkpoint from g1_gain.sh.")
        action_cfg = cfg.actions.joint_gain
        action_cfg.learn_gains = getattr(action_cfg, "learn_gains", True)
        action_cfg.full_gain_scope = getattr(action_cfg, "full_gain_scope", False)
        action_cfg.full_gain_observation = getattr(action_cfg, "full_gain_observation", False)
        if args.fixed_pd and action_cfg.learn_gains:
            raise ValueError("Cannot resume a variable-gain checkpoint as fixed PD.")
    else:
        cfg, agent = G1GainFlatEnvCfg(), runner_config()
        cfg.scene.num_envs, cfg.seed = 2048, 42
        action_cfg = cfg.actions.joint_gain
        action_cfg.learn_gains = not (args.fixed_pd or args.gain_scope == "fixed")
        action_cfg.full_gain_scope = args.gain_scope == "full"
        action_cfg.full_gain_observation = args.gain_scope is not None
        gain_dim = 74 if action_cfg.full_gain_scope else 24
        agent["policy"].update(position_dim=37, gain_dim=gain_dim if action_cfg.learn_gains else 0)

    args.num_envs = cfg.scene.num_envs if args.num_envs is None else args.num_envs
    args.seed = cfg.seed if args.seed is None else args.seed
    cfg.scene.num_envs, cfg.seed, cfg.sim.device = args.num_envs, args.seed, args.device
    scope = ("full" if action_cfg.full_gain_scope else "lower") if action_cfg.learn_gains else "fixed"
    action_dim = agent["policy"]["position_dim"] + agent["policy"]["gain_dim"]
    default_parent = ROOT / "runs" / ("g1_gain" if action_cfg.learn_gains else "g1_fixed_pd_control")
    directory = new_directory(args.output_dir, default_parent)
    cfg.log_dir = str(directory)
    save_configs(directory, cfg, agent)
    save_json(directory / "run.json", {
        "task": TASK, "control_mode": "fixed_pd" if scope == "fixed" else "variable_gain",
        "gain_scope": scope, "full_gain_observation": action_cfg.full_gain_observation,
        "seed": args.seed, "num_envs": args.num_envs,
        "max_iterations": args.max_iterations, "entropy_coef": agent["algorithm"]["entropy_coef"],
        "resume": str(args.resume) if args.resume else None,
        "versions": {package: version(package) for package in ("isaaclab", "isaacsim", "rsl-rl-lib", "torch")},
    })
    print(f"G1 {scope} gain scope, {action_dim} actions, output: {directory}", flush=True)
    env = make_env(args, cfg, agent)
    try:
        runner = G1TrainingRunner(env, agent, log_dir=str(directory), device=args.device)
        runner.add_git_repo_to_log(__file__)
        if args.resume:
            runner.load(str(args.resume), load_optimizer=True, map_location=args.device)
            runner.current_learning_iteration += 1
        first = runner.current_learning_iteration
        remaining = args.max_iterations - first
        if remaining < 1:
            raise ValueError("Checkpoint already reached the requested total updates.")
        print(f"[G1] Starting iterations {first}–{args.max_iterations - 1} "
              f"({remaining} PPO updates)", flush=True)
        runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=True)
    finally:
        env.close()


def iteration(path):
    match = re.fullmatch(r"model_(\d+)\.pt", path.name)
    if not match:
        raise ValueError(f"Expected a checkpoint named model_<iteration>.pt: {path}")
    return int(match[1])


def shortlist(args):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    run = args.run_dir.expanduser().resolve(strict=True)
    event = EventAccumulator(str(run), size_guidance={"scalars": 0}).Reload()
    reward = {item.step: item.value for item in event.Scalars("Train/mean_reward")}
    contact = {item.step: item.value for item in event.Scalars("Episode_Termination/base_contact")}
    window, span = 50, 100
    smoothed = {}
    for step in sorted(reward):
        values = [reward.get(i, float("nan")) for i in range(step - window + 1, step + 1)]
        if all(math.isfinite(value) for value in values):
            smoothed[step] = median(values)
    if len(smoothed) < span:
        raise ValueError("Not enough complete reward history to find a plateau.")
    baseline = next(iter(smoothed.values()))
    top_reward = quantiles(smoothed.values(), n=10, method="inclusive")[-1]
    if top_reward <= baseline:
        print("No sustained reward improvement over the first complete window.")
        return
    cutoff = baseline + 0.90 * (top_reward - baseline)
    checkpoints = sorted(run.glob("model_*.pt"), key=iteration)
    streak = 0
    starts = set()
    for step, reward_median in smoothed.items():
        streak = streak + 1 if reward_median >= cutoff and step - 1 in smoothed else int(reward_median >= cutoff)
        if streak >= span:
            starts.add(step - span + 1)
    for start in sorted(starts):
        early = [path for path in checkpoints if start <= iteration(path) <= start + span]
        rates = [contact.get(i, float("nan")) for i in range(start, start + span)]
        if len(early) < 2 or not all(math.isfinite(rate) for rate in rates):
            continue
        mid = span // 2
        first, second = median(rates[:mid]), median(rates[mid:])
        if second > first + 0.05:
            continue
        print(f"Plateau {start}–{start + span - 1}, median reward cutoff {cutoff:.3f}, "
              f"torso contact {first:.1%} → {second:.1%}")
        for path in early[:3]:
            print(path)
        return
    print("No qualifying plateau with saved checkpoints and stable torso contact.")


def evaluate(args, app):
    from go2_gain.g1_env import G1GainFlatEnvCfg, sample_gain_replay
    from go2_gain.learning import GainRunner
    from isaacsim.core.utils.stage import create_new_stage

    checkpoints = sorted({p.expanduser().resolve(strict=True) for p in args.checkpoint}, key=iteration)
    directory = new_directory(args.output_dir, checkpoints[0].parent / "evaluation")
    print(f"Evaluation output: {directory}", flush=True)
    summary = []
    for i, checkpoint in enumerate(checkpoints):
        args.checkpoint = checkpoint
        cfg, _ = restore_configs(checkpoint)
        if type(cfg) is not G1GainFlatEnvCfg:
            raise ValueError(f"Expected a checkpoint from g1_gain.sh: {checkpoint}")
        results = []
        for speed in SPEEDS:
            if i or results:
                create_new_stage()
            trace = directory / f"{i + 1}_{checkpoint.stem}_{speed}_mps.csv"
            results.append(evaluate_speed(args, speed, app, runner_type=GainRunner,
                                          trace_path=trace, sample_func=sample_gain_replay))
        candidate = {"checkpoint": str(checkpoint), "results": results}
        if args.max_rmse is not None:
            candidate["passed"] = all(
                result["completed"] == args.num_envs and result["vx_rmse_m_s"] <= limit
                for result, limit in zip(results, args.max_rmse, strict=True)
            )
        summary.append(candidate)
        print(candidate, flush=True)
        save_json(directory / "summary.json", {
            "num_envs": args.num_envs, "seed": args.seed, "duration_s": 20.0,
            "max_rmse_m_s": args.max_rmse, "candidates": summary,
        })
    if args.max_rmse is not None:
        first = next((item["checkpoint"] for item in summary if item["passed"]), None)
        print(f"Earliest passing checkpoint: {first or 'none'}", flush=True)


def main():
    args = parse_args()
    if args.mode == "candidates":
        shortlist(args)
        return
    launcher = launch(args)
    try:
        import isaaclab_tasks  # noqa: F401 -- registers the official G1 task

        if args.mode == "train":
            train(args)
        else:
            evaluate(args, launcher.app)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        sys.exit(1)
    else:
        launcher.app.close()


if __name__ == "__main__":
    main()
