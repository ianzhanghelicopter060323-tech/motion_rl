"""Train the official flat G1 PPO policy or evaluate a saved baseline."""

import argparse
import os
from pathlib import Path

from gain_run import (
    ROOT, launch, new_directory, positive_int, restore_configs, save_configs, save_json,
)

TASK = "Isaac-Velocity-Flat-G1-v0"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train")
    train.add_argument("--max_iterations", type=positive_int, default=200)
    train.add_argument("--preflight", action="store_true",
                       help="Initialize the G1 task and run one inference step without training.")
    evaluate = modes.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    for mode, count in ((train, 2048), (evaluate, 32)):
        mode.add_argument("--num_envs", type=positive_int, default=count)
        mode.add_argument("--seed", type=int, default=42)
        mode.add_argument("--device", default="cuda:0")
        mode.add_argument("--gui", dest="headless", action="store_false")
        mode.add_argument("--output_dir", type=Path)
    return parser.parse_args()


def make_env(args, cfg, agent, render_mode=None):
    import gymnasium as gym
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    local_usd = os.environ.get("MOTION_RL_G1_USD")
    if local_usd:
        usd = Path(local_usd).expanduser().resolve(strict=True)
        if not usd.is_file():
            raise ValueError(f"G1 USD must be a file: {usd}")
        cfg.scene.robot.spawn.usd_path = str(usd)

    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.scene.num_envs = args.num_envs
    return RslRlVecEnvWrapper(
        gym.make(TASK, cfg=cfg, render_mode=render_mode), clip_actions=agent.get("clip_actions"),
    )


def train(args):
    from isaaclab_tasks.utils import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner

    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point").to_dict()
    agent.update(seed=args.seed, device=args.device, max_iterations=args.max_iterations)
    if args.preflight:
        preflight(args, cfg, agent)
        return
    directory = new_directory(args.output_dir, ROOT / "runs" / "g1_fixed_pd")
    print(f"Training output: {directory}", flush=True)
    cfg.log_dir = str(directory)
    cfg.seed, cfg.sim.device, cfg.scene.num_envs = args.seed, args.device, args.num_envs
    save_configs(directory, cfg, agent)
    env = make_env(args, cfg, agent)
    try:
        runner = OnPolicyRunner(env, agent, log_dir=str(directory), device=args.device)
        runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    finally:
        env.close()


def preflight(args, cfg, agent):
    import torch
    from rsl_rl.runners import OnPolicyRunner

    if torch.device(args.device).type != "cuda":
        raise ValueError("GPU preflight requires a CUDA device")
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, "
          f"{torch.cuda.get_device_name(args.device)}, "
          f"capability {torch.cuda.get_device_capability(args.device)}", flush=True)
    env = make_env(args, cfg, agent)
    try:
        runner = OnPolicyRunner(env, agent, log_dir=None, device=args.device)
        policy = runner.get_inference_policy(device=args.device)
        with torch.inference_mode():
            actions = policy(env.get_observations())
            obs, rewards, _, _ = env.step(actions)
            if not all(torch.isfinite(value).all().item() for value in (actions, rewards, *obs.values())):
                raise RuntimeError("G1 preflight produced non-finite output")
        print(f"G1 preflight passed: {env.num_envs} environments, {env.num_actions} actions", flush=True)
    finally:
        env.close()


def sample_forward_speed(env):
    # Reward terms run after physics and before automatic reset, including on a fall.
    vx = env.scene["robot"].data.root_lin_vel_b[:, 0]
    env.extras["evaluation_vx"] = vx.clone()
    return vx.new_zeros(vx.shape)


def configure_forward_replay(cfg, speed, duration_s):
    cfg.observations.policy.enable_corruption = False
    cfg.episode_length_s = duration_s
    cmd = cfg.commands.base_velocity
    cmd.heading_command = False
    cmd.ranges.heading = None
    cmd.rel_standing_envs = cmd.rel_heading_envs = 0.0
    cmd.ranges.lin_vel_x = (speed, speed)
    cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0.0, 0.0)
    cmd.resampling_time_range = (duration_s + 1.0, duration_s + 1.0)


def evaluate_speed(args, speed, app, runner_type=None, trace_path=None,
                   sample_func=sample_forward_speed, foot_trace_path=None):
    import torch
    from isaaclab.managers import RewardTermCfg
    from rsl_rl.runners import OnPolicyRunner

    cfg, agent = restore_configs(args.checkpoint)
    configure_forward_replay(cfg, speed, 20.0)
    cfg.rewards.evaluation_sample = RewardTermCfg(func=sample_func, weight=1.0)
    env = make_env(args, cfg, agent)
    try:
        runner = (runner_type or OnPolicyRunner)(env, agent, log_dir=None, device=args.device)
        runner.load(str(args.checkpoint), load_optimizer=False, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)
        foot_trace = None
        if foot_trace_path is not None:
            from g1_gain.foot_trace import FootTrace
            env.unwrapped._capture_foot_trajectory = True
            foot_trace = FootTrace(env.unwrapped.step_dt, speed)
        obs = env.get_observations()
        active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        steps = torch.zeros_like(active, dtype=torch.long)
        error = torch.zeros_like(active, dtype=torch.float64)
        fell = torch.zeros_like(active)
        trace = []
        control_totals = {}
        gait = None
        with torch.inference_mode():
            for _ in range(env.max_episode_length):
                if not app.is_running():
                    raise RuntimeError("Simulator closed during evaluation")
                obs, _, done, extras = env.step(policy(obs))
                vx = extras["evaluation_vx"][active]
                if "evaluation_feet" in extras:
                    if gait is None:
                        from g1_gain.evaluation import GaitMetrics

                        gait = GaitMetrics(env.num_envs, env.device, env.unwrapped.step_dt)
                    gait.update(extras["evaluation_feet"], active, extras.get("evaluation_landings"))
                if foot_trace is not None:
                    foot_trace.append(extras, active, env.unwrapped.reset_terminated)
                error[active] += (vx - speed).square().double()
                for name, value in extras.get("evaluation_control", {}).items():
                    control_totals[name] = control_totals.get(name, 0) + value[active].sum()
                if trace_path is not None:
                    trace.append(torch.stack((active.sum().float(), vx.mean())))
                steps += active
                fell |= active & env.unwrapped.reset_terminated
                active &= ~done.bool()
                if not active.any():
                    break
        if active.any():
            raise RuntimeError("First episodes exceeded configured time limit")
        if trace_path is not None:
            import csv

            with trace_path.open("w", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(("time_s", "command_m_s", "active_envs", "mean_vx_m_s"))
                for i, (count, mean_vx) in enumerate(torch.stack(trace).tolist(), 1):
                    writer.writerow((i * env.unwrapped.step_dt, speed, int(count), mean_vx))
        valid_steps = steps.sum().item()
        summary = dict(speed_m_s=speed, completed=(~fell).sum().item(), falls=fell.sum().item(),
                       completion_rate=(~fell).float().mean().item(),
                       mean_duration_s=steps.float().mean().item() * env.unwrapped.step_dt,
                       valid_steps=valid_steps, vx_rmse_m_s=(error.sum() / valid_steps).sqrt().item())
        if foot_trace is not None:
            summary["foot_trajectory"] = foot_trace.save(foot_trace_path)
        if gait is not None:
            summary["gait_diagnostics"] = gait.summary(valid_steps)
        if control_totals:
            names, totals = zip(*control_totals.items())
            summary["control_diagnostics"] = dict(zip(names, (torch.stack(totals) / valid_steps).tolist()))
        return summary
    finally:
        env.close()


def main(args, app):
    import isaaclab_tasks  # noqa: F401 -- registers the official G1 task

    if args.mode == "train":
        train(args)
        return
    from isaacsim.core.utils.stage import create_new_stage

    args.checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    directory = new_directory(args.output_dir, args.checkpoint.parent / "evaluation")
    results = []
    for speed in (0.5, 1.0):
        if results:
            create_new_stage()
        results.append(evaluate_speed(args, speed, app))
        print(results[-1], flush=True)
    save_json(directory / "summary.json", dict(task=TASK, checkpoint=str(args.checkpoint),
              seed=args.seed, num_envs=args.num_envs, results=results))
    print(f"Evaluation output: {directory}", flush=True)


if __name__ == "__main__":
    args = parse_args()
    launcher = launch(args)
    try:
        main(args, launcher.app)
    finally:
        launcher.app.close()
