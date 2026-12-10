"""Replay one Go2 checkpoint at fixed forward speeds and save first-episode metrics."""

import argparse
import csv
import json
import sys
from pathlib import Path

from gain_run import (
    launch, make_env, new_directory, positive_float, positive_int,
    restore_configs, save_json, simulation_arguments,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint alongside its original params/ directory.")
    parser.add_argument("--num_envs", type=positive_int, default=64)
    parser.add_argument("--seed", type=int, default=42, help="Same initial seed for every tested speed.")
    parser.add_argument("--duration_s", type=positive_float, default=20.0)
    parser.add_argument("--speeds", type=positive_float, nargs="+", default=[1.0, 2.0], help="Forward speeds in m/s (default: 1 2).")
    parser.add_argument("--joint", default="FL_calf_joint", help="Joint to trace for environment zero.")
    parser.add_argument("--output_dir", type=Path, help="Empty output directory (default: checkpoint directory/evaluation/<timestamp>).")
    simulation_arguments(parser)
    args = parser.parse_args()
    if len(set(args.speeds)) != len(args.speeds):
        parser.error("--speeds must contain distinct values")
    args.checkpoint = args.checkpoint.expanduser().resolve()
    return args


def evaluate_speed(args, speed, directory, app):
    import torch
    from isaaclab.utils.io import dump_yaml
    from go2_gain.env import configure_evaluation
    from go2_gain.evaluation import FirstEpisodes
    from go2_gain.learning import GainRunner

    cfg, agent_cfg = restore_configs(args.checkpoint)
    configure_evaluation(cfg, speed, args.duration_s)
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.log_dir = str(directory)
    directory.mkdir()
    dump_yaml(str(directory / "env.yaml"), cfg)
    env = make_env(cfg)
    try:
        robot = env.unwrapped.scene["robot"]
        joint_names = list(robot.joint_names)
        if args.joint not in joint_names:
            raise ValueError(f"Unknown joint {args.joint!r}; available joints: {joint_names}")
        joint = joint_names.index(args.joint)
        runner = GainRunner(env, agent_cfg, log_dir=None, device=args.device)
        runner.load(str(args.checkpoint), load_optimizer=False, map_location=args.device)
        policy = runner.get_inference_policy(device=env.device)
        dt = env.unwrapped.step_dt
        stats = FirstEpisodes(env.num_envs, env.max_episode_length, dt, speed)
        observation = env.get_observations()
        trace_keys = ("command_x", "vx", "q_ref", "kp", "kd", "requested_torque", "applied_torque")
        with (directory / "joint_trace.csv").open("w", newline="") as trace, torch.inference_mode():
            writer = csv.writer(trace)
            writer.writerow(("time_s", "env_id", "joint", *trace_keys, "fell", "timed_out"))
            while stats.active.any():
                if not app.is_running():
                    raise RuntimeError("Simulator closed before evaluation finished.")
                observation, _, _, extras = env.step(policy(observation))
                metrics = extras["gain_metrics"]
                terminated = env.unwrapped.reset_terminated.cpu().numpy()
                timed_out = env.unwrapped.reset_time_outs.cpu().numpy()
                if stats.active[0]:
                    values = [metrics[k][0] for k in trace_keys[:2]]
                    values.extend(metrics[k][0, joint] for k in trace_keys[2:])
                    writer.writerow(((stats.steps[0] + 1) * dt, 0, args.joint,
                                     *torch.stack(values).tolist(), int(terminated[0]), int(timed_out[0])))
                scalar_keys = ("vx", "command_x", "mean_abs_torque", "mean_joint_power")
                stats.update(*(metrics[k].cpu().numpy() for k in scalar_keys), terminated, timed_out)
        summary, episodes = stats.results()
        with (directory / "episodes.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(episodes[0]))
            writer.writeheader()
            writer.writerows(episodes)
        print(json.dumps(summary), flush=True)
        return summary
    finally:
        env.close()


def evaluate(args, app):
    from isaacsim.core.utils.stage import create_new_stage
    from go2_gain import TASK_ID
    from go2_gain.evaluation import compare_with_go1_nc

    directory = new_directory(args.output_dir, args.checkpoint.parent / "evaluation")
    print(f"Evaluation output: {directory}", flush=True)
    summaries = []
    for i, speed in enumerate(args.speeds):
        if i:
            create_new_stage()
        print(f"Evaluating {speed:g} m/s with {args.num_envs} environments", flush=True)
        speed_dir = directory / f"speed_{speed}"
        summaries.append(evaluate_speed(args, speed, speed_dir, app))
    comparison = compare_with_go1_nc(summaries)
    with (directory / "comparison.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    save_json(directory / "summary.json", {
        "task": TASK_ID, "checkpoint": str(args.checkpoint), "argv": sys.argv,
        "seed": args.seed, "joint": args.joint, "requested_duration_s": args.duration_s,
        "aggregation": "pooled first-episode control steps including startup and terminal samples",
        "comparison_reference": "GainAdaptor, Table IV, Go1 NC (arXiv:2412.09520)",
        "results": summaries,
    })


if __name__ == "__main__":
    args = parse_args()
    launcher = launch(args)
    try:
        evaluate(args, launcher.app)
    finally:
        launcher.app.close()
