"""Record the archived pre-phase G1 policy at 0.5 and 1.0 m/s."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from gain_run import ROOT, new_directory, positive_float, save_json

SPEEDS = (0.5, 1.0)
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


def main():
    workspace = Path(os.environ.get("MOTION_RL_WORKSPACE", "/root/autodl-tmp/motion_ws"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=workspace / "replay-inputs/g1-exp02/model_400.pt")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--duration-s", type=positive_float, default=20.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    params = checkpoint.parent / "params"
    inputs = [checkpoint, params / "env.pkl", params / "agent.json"]
    hashes = {str(path.relative_to(checkpoint.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in inputs}
    render_env = dict(os.environ)
    deps = workspace / "replay-tools/g1-egl"
    render_env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(deps), render_env.get("PYTHONPATH"))))
    libegl = deps / "usr/lib/x86_64-linux-gnu/libEGL.so.1"
    if libegl.is_file():
        render_env.setdefault("GLCONTEXT_LINUX_LIBEGL", str(libegl))
    subprocess.run([sys.executable, "-c",
                    "import moderngl; moderngl.create_standalone_context(backend='egl').release()"],
                   env=render_env, check=True)
    output = new_directory(args.output_dir, workspace / "runs/g1_early_replay")
    print(f"G1 early replay output: {output}", flush=True)
    save_json(output / "protocol.json", {
        "checkpoint": str(checkpoint), "input_sha256": hashes,
        "seed": args.seed, "device": args.device, "duration_s": args.duration_s,
        "speeds_m_s": SPEEDS, "num_envs": 1, "foot_order": FEET,
    })
    for speed in SPEEDS:
        stem = f"{checkpoint.stem}_{speed:.1f}mps"
        mesh = output / f"{stem}_mesh.npz"
        trace = output / f"{stem}_feet.npz"
        video = output / f"{stem}.mp4"
        subprocess.run([
            sys.executable, "-u", str(ROOT / "script/record_g1.py"),
            "--checkpoint", str(checkpoint), "--speed", str(speed), "--duration_s", str(args.duration_s),
            "--seed", str(args.seed), "--device", args.device, "--mesh-data", "--output", str(mesh),
            "--foot-trace", str(trace),
        ], check=True)
        subprocess.run([
            sys.executable, "-u", str(ROOT / "script/render_g1_mesh.py"),
            "--input", str(mesh), "--output", str(video),
        ], env=render_env, check=True)
    print(f"Replay complete: {output}", flush=True)


if __name__ == "__main__":
    main()
