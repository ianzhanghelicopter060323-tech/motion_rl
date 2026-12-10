"""Record a deterministic Go2 checkpoint replay to an MP4 on a headless server."""

import argparse
import sys
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory

from gain_run import make_env, positive_float, positive_int, restore_configs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=positive_float, default=1.0)
    parser.add_argument("--duration_s", type=positive_float, default=8.0)
    parser.add_argument("--frame_stride", type=positive_int, default=2,
                        help="Record one frame per this many control steps.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must end in .mp4")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    return args


def record(args):
    import imageio.v2 as imageio
    import torch
    from go2_gain.env import configure_evaluation
    from go2_gain.learning import GainRunner

    cfg, agent_cfg = restore_configs(args.checkpoint)
    configure_evaluation(cfg, args.speed, args.duration_s)
    cfg.collect_gain_metrics = False
    cfg.scene.num_envs = 1
    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.asset_name = "robot"
    cfg.viewer.eye = (1.8, -2.9, 1.35)
    cfg.viewer.lookat = (0.1, 0.0, -0.12)
    cfg.viewer.resolution = (960, 540)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = make_env(cfg, render_mode="rgb_array")
    try:
        runner = GainRunner(env, agent_cfg, log_dir=None, device=args.device)
        runner.load(str(args.checkpoint), load_optimizer=False, map_location=args.device)
        policy = runner.get_inference_policy(device=env.device)
        fps = 1 / (env.unwrapped.step_dt * args.frame_stride)
        with TemporaryDirectory(dir=args.output.parent) as temp, torch.inference_mode():
            video = Path(temp) / args.output.name
            with imageio.get_writer(video, fps=fps, codec="libx264",
                                    macro_block_size=1, pixelformat="yuv420p",
                                    output_params=["-movflags", "+faststart"]) as writer:
                obs = env.get_observations()
                for step in range(env.max_episode_length):
                    if step % args.frame_stride == 0:
                        writer.append_data(env.unwrapped.render())
                    obs, _, done, _ = env.step(policy(obs))
                    if bool(done[0]):
                        break
            video.rename(args.output)
        print(f"Saved {args.output}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    args = parse_args()
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, enable_cameras=True, device=args.device)
    try:
        record(args)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    else:
        launcher.app.close()
