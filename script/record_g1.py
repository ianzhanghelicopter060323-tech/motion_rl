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
    parser.add_argument("--foot-trace", type=Path,
                        help="Export per-control-step ankle positions and contact alongside mesh data.")
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--skeleton", action="store_true",
                      help="Draw simulated link poses without the Isaac RTX renderer.")
    view.add_argument("--mesh-data", action="store_true",
                      help="Export USD meshes and simulated link poses to an NPZ for offline rendering.")
    args = parser.parse_args()
    args.num_envs = 1
    args.checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    args.output = args.output.expanduser().resolve()
    suffix = ".npz" if args.mesh_data else ".mp4"
    if args.output.suffix.lower() != suffix or args.output.exists():
        parser.error(f"--output must specify a new {suffix} file")
    if args.foot_trace is not None:
        args.foot_trace = args.foot_trace.expanduser().resolve()
        if (not args.mesh_data or args.foot_trace.suffix.lower() != ".npz"
                or args.foot_trace.exists() or args.foot_trace == args.output):
            parser.error("--foot-trace requires --mesh-data and a separate new .npz file")
    return args


def skeleton_renderer(env, speed, checkpoint_name, control_label):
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
        draw.text((27, 12), f"UNITREE G1   |   {control_label}", font=title, fill="#e5edf8")
        vx = robot.data.root_lin_vel_b[0, 0].item()
        displacement = np.linalg.norm(root_pos[:2] - origin)
        draw.text((28, 53), f"Command {speed:.1f} m/s     Measured vx {vx:+.2f} m/s     "
                            f"Displacement {displacement:.2f} m     {step * env.unwrapped.step_dt:05.2f} s",
                  font=font, fill="#bac9df")
        draw.text((28, 506), f"Isaac Lab replay  /  {checkpoint_name}  /  simulated link positions",
                  font=font, fill="#bac9df")
        return np.asarray(image)

    return frame


class AnkleTrace:
    def __init__(self, env):
        self.robot = env.scene["robot"].data
        self.sensor = env.scene.sensors["contact_forces"]
        self.names = ("left_ankle_roll_link", "right_ankle_roll_link")
        self.ankles = [env.scene["robot"].body_names.index(name) for name in self.names]
        self.sensors = [self.sensor.body_names.index(name) for name in self.names]
        self.dt = env.step_dt
        self.samples = []

    def append(self):
        import torch

        contact = self.sensor.data.current_contact_time[0, self.sensors] > 0
        self.samples.append(torch.cat((
            self.robot.body_link_pos_w[0, self.ankles].flatten(),
            self.robot.root_pos_w[0], self.robot.heading_w[:1],
            self.robot.root_lin_vel_b[0, :1], contact,
        )))

    def save(self, path, speed, terminated):
        import numpy as np
        import torch

        samples = torch.stack(self.samples).cpu().numpy()
        ankles = samples[:, :6].reshape(-1, 2, 3)
        root = samples[:, 6:9]
        yaw = samples[:, 9]
        heading = np.column_stack((np.cos(yaw), np.sin(yaw)))
        forward = ((ankles[..., :2] - root[:, None, :2]) * heading[:, None, :]).sum(axis=-1)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, time_s=np.arange(len(samples)) * self.dt, dt=self.dt,
            command_vx_m_s=speed, foot_order=self.names, ankle_world_xyz_m=ankles,
            root_world_xyz_m=root, heading_rad=yaw, ankle_forward_m=forward,
            body_vx_m_s=samples[:, 10], contact=samples[:, 11:].astype(bool),
            episode_duration_s=len(samples) * self.dt, terminated=terminated,
        )


def record(args, app):
    import imageio.v2 as imageio
    import isaaclab_tasks  # noqa: F401 -- registers the official G1 task
    import torch
    from rsl_rl.runners import OnPolicyRunner
    from go2_gain.g1_env import G1GainFlatEnvCfg
    from go2_gain.learning import GainRunner

    cfg, agent = restore_configs(args.checkpoint)
    is_gain_task = isinstance(cfg, G1GainFlatEnvCfg)
    runner_type = GainRunner if is_gain_task else OnPolicyRunner
    gain_dim = agent["policy"].get("gain_dim", 0) if is_gain_task else 0
    control_label = {0: "FIXED PD", 24: "LOWER-LIMB GAINS", 74: "FULL-BODY GAINS"}[gain_dim]
    configure_forward_replay(cfg, args.speed, args.duration_s)
    cfg.commands.base_velocity.debug_vis = False
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.asset_name = "robot"
    cfg.viewer.eye = (2.5, -3.4, 1.15)
    cfg.viewer.lookat = (0.0, 0.0, -0.15)
    cfg.viewer.resolution = (960, 540)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = make_env(args, cfg, agent, render_mode=None if args.skeleton or args.mesh_data else "rgb_array")
    try:
        runner = runner_type(env, agent, log_dir=None, device=args.device)
        runner.load(str(args.checkpoint), load_optimizer=False, map_location=args.device)
        policy = runner.get_inference_policy(device=env.device)
        frame_stride = 1 if args.foot_trace is not None else 2
        if args.mesh_data:
            import numpy as np
            from g1_mesh_scene import collect_meshes

            robot = env.unwrapped.scene["robot"]
            meshes = collect_meshes(env)
            ankle_trace = AnkleTrace(env.unwrapped) if args.foot_trace is not None else None
            terminated = False
            pos, quat, root, speed = [], [], [], []
            with torch.inference_mode():
                obs = env.get_observations()
                for step in range(env.max_episode_length):
                    if not app.is_running():
                        raise RuntimeError("Simulator closed during recording")
                    if ankle_trace is not None:
                        ankle_trace.append()
                    if step % frame_stride == 0:
                        pos.append(robot.data.body_link_pos_w[0].cpu().numpy())
                        quat.append(robot.data.body_link_quat_w[0].cpu().numpy())
                        root.append(robot.data.root_pos_w[0].cpu().numpy())
                        speed.append(robot.data.root_lin_vel_b[0, 0].item())
                    obs, _, done, _ = env.step(policy(obs))
                    if bool(done[0]):
                        terminated = bool(env.unwrapped.reset_terminated[0])
                        break
            if ankle_trace is not None:
                ankle_trace.save(args.foot_trace, args.speed, terminated)
            np.savez_compressed(args.output, **meshes, pos=pos, quat=quat, root=root, speed=speed,
                                fps=1 / (env.unwrapped.step_dt * frame_stride),
                                command=args.speed, checkpoint=args.checkpoint.name, control=control_label)
            print(f"Saved {args.output} ({len(pos)} poses)", flush=True)
            return
        if args.skeleton:
            render = skeleton_renderer(env, args.speed, args.checkpoint.name, control_label)
        else:
            render = lambda _: env.unwrapped.render()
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

    launcher = AppLauncher(headless=True, enable_cameras=not (args.skeleton or args.mesh_data), device=args.device)
    try:
        record(args, launcher.app)
    finally:
        launcher.app.close()
