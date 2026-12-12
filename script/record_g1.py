"""Record an official G1 checkpoint at a fixed forward speed."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from g1_baseline import configure_forward_replay, make_env
from gain_run import positive_float, restore_configs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=positive_float, required=True)
    parser.add_argument("--duration_s", type=positive_float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skeleton", action="store_true",
                        help="Draw simulated link poses without the Isaac RTX renderer.")
    args = parser.parse_args()
    args.num_envs = 1
    args.checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    args.output = args.output.expanduser().resolve()
    if args.output.suffix.lower() != ".mp4" or args.output.exists():
        parser.error("--output must specify a new .mp4 file")
    return args


def skeleton_renderer(env, speed, checkpoint_name):
    import numpy as np
    import omni.usd
    from PIL import Image, ImageDraw, ImageFont
    from pxr import Usd, UsdPhysics

    robot = env.unwrapped.scene["robot"]
    names = {name: index for index, name in enumerate(robot.body_names)}
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath("/World/envs/env_0/Robot")
    edges = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        bodies = joint.GetBody0Rel().GetTargets() + joint.GetBody1Rel().GetTargets()
        if len(bodies) != 2 or not all(body.name in names for body in bodies):
            continue
        start, end = (body.name for body in bodies)
        if any(part in end for part in ("finger", "_hand_", "_palm", "_zero_", "_one_", "_two_",
                                        "_three_", "_four_", "_five_", "_six_")):
            continue
        color = "#48c5f4" if end.startswith("left_") else "#ffad72" if end.startswith("right_") else "#e5edf8"
        edges.append((names[start], names[end], color))
    if not edges:
        raise RuntimeError("Could not read the G1 articulation links")

    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    title = ImageFont.truetype("DejaVuSans.ttf", 30)
    qw, _, _, qz = robot.data.root_quat_w[0].tolist()
    heading = 2 * np.arctan2(qz, qw)
    angle = heading - 1.0
    camera = np.array([np.cos(angle), np.sin(angle), 0])
    right = np.array([-np.sin(angle), np.cos(angle), 0])
    up = np.array([0, 0, 0.93]) - 0.37 * camera
    origin = robot.data.root_pos_w[0, :2].cpu().numpy().copy()

    def frame(step):
        positions = robot.data.body_pos_w[0].cpu().numpy()
        root_pos = robot.data.root_pos_w[0].cpu().numpy()
        center = np.array([*root_pos[:2], 0.58])

        def project(point):
            offset = point - center
            return (480 + 255 * (offset @ right), 284 - 255 * (offset @ up))

        image = Image.new("RGB", (960, 540), "#111a29")
        draw = ImageDraw.Draw(image)
        x, y = np.floor(root_pos[:2]).astype(int)
        for i in range(-5, 6):
            draw.line([project([x+i, y-5, 0]), project([x+i, y+5, 0])], fill="#2b3b51")
            draw.line([project([x-5, y+i, 0]), project([x+5, y+i, 0])], fill="#2b3b51")
        for start, end, color in sorted(edges, key=lambda edge: positions[edge[1]] @ camera):
            a, b = project(positions[start]), project(positions[end])
            draw.line([a, b], fill=color, width=9)
            draw.ellipse((b[0]-5, b[1]-5, b[0]+5, b[1]+5), fill=color)
        draw.rectangle((0, 0, 960, 88), fill="#111a29")
        draw.text((27, 12), "UNITREE G1   |   FIXED PD", font=title, fill="#e5edf8")
        vx = robot.data.root_lin_vel_b[0, 0].item()
        displacement = np.linalg.norm(root_pos[:2] - origin)
        draw.text((28, 53), f"Command {speed:.1f} m/s     Measured vx {vx:+.2f} m/s     "
                            f"Displacement {displacement:.2f} m     {step * env.unwrapped.step_dt:05.2f} s",
                  font=font, fill="#bac9df")
        draw.text((28, 506), f"Isaac Lab replay  /  {checkpoint_name}  /  simulated link positions",
                  font=font, fill="#bac9df")
        return np.asarray(image)

    return frame


def record(args, app):
    import imageio.v2 as imageio
    import isaaclab_tasks  # noqa: F401 -- registers the official G1 task
    import torch
    from rsl_rl.runners import OnPolicyRunner

    cfg, agent = restore_configs(args.checkpoint)
    configure_forward_replay(cfg, args.speed, args.duration_s)
    cfg.commands.base_velocity.debug_vis = False
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.asset_name = "robot"
    cfg.viewer.eye = (2.5, -3.4, 1.15)
    cfg.viewer.lookat = (0.0, 0.0, -0.15)
    cfg.viewer.resolution = (960, 540)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = make_env(args, cfg, agent, render_mode=None if args.skeleton else "rgb_array")
    try:
        runner = OnPolicyRunner(env, agent, log_dir=None, device=args.device)
        runner.load(str(args.checkpoint), load_optimizer=False, map_location=args.device)
        policy = runner.get_inference_policy(device=env.device)
        if args.skeleton:
            render = skeleton_renderer(env, args.speed, args.checkpoint.name)
        else:
            render = lambda _: env.unwrapped.render()
        frame_stride = 2
        fps = 1 / (env.unwrapped.step_dt * frame_stride)
        with TemporaryDirectory(dir=args.output.parent) as temp, torch.inference_mode():
            video = Path(temp) / args.output.name
            with imageio.get_writer(video, fps=fps, codec="libx264", macro_block_size=1,
                                    pixelformat="yuv420p", output_params=["-movflags", "+faststart"]) as writer:
                obs = env.get_observations()
                for step in range(env.max_episode_length):
                    if not app.is_running():
                        raise RuntimeError("Simulator closed during recording")
                    if step % frame_stride == 0:
                        writer.append_data(render(step))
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

    launcher = AppLauncher(headless=True, enable_cameras=not args.skeleton, device=args.device)
    try:
        record(args, launcher.app)
    finally:
        launcher.app.close()
