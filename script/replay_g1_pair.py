"""Replay archived G1 experiments 09 (left) and 10 (right) on the same clock."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import imageio_ffmpeg
import numpy as np

from gain_run import ROOT, new_directory, positive_float, save_json

MODELS = {
    "exp09": ("model_699.pt", "059fd60cb5aec9ad51f8690175df09723a552b844edd9ca3bd4e572016b79dc5"),
    "exp10": ("model_399.pt", "e37876ef18944fb1a7cb0595b812f1fcc11d3a70a50c160d374362ddfcd244ed"),
}


def encode(out, masters, frames):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for name in [*masters, "pair_09_10"]:
        inputs = [masters[name]] if name in masters else list(masters.values())
        args = [arg for path in inputs for arg in ("-threads", "4", "-i", str(path))]
        join = ("[0:v]crop=960:1080[a];[1:v]crop=960:1080[b];[a][b]hstack,"
                if len(inputs) == 2 else "")
        for tag, timing, count in (("1x", "framestep=2,", (frames+1)//2), ("0.5x", "", frames)):
            path = out / f"{name}_{tag}.mp4"
            subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-n", *args, "-filter_complex",
                            join + timing + "settb=1/25,setpts=N", "-r", "25", "-c:v", "libx264",
                            "-threads", "4", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(path)], check=True)
            if imageio_ffmpeg.count_frames_and_secs(str(path))[0] != count:
                raise RuntimeError(f"Unexpected frame count: {path}")
            print(path, count, flush=True)


def main():
    workspace = Path(os.environ.get("MOTION_RL_WORKSPACE", "/root/autodl-tmp/motion_ws"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=workspace / "replay-inputs/g1-pair-0910")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--duration-s", type=positive_float, default=20.0)
    args = parser.parse_args()
    frames = round(args.duration_s * 50)
    inputs = args.inputs.resolve()
    hashes = {}
    for name, (model, expected) in MODELS.items():
        for item in (model, "params/agent.json", "params/env.pkl", "params/env.yaml"):
            hashes[f"{name}/{item}"] = hashlib.sha256((inputs / name / item).read_bytes()).hexdigest()
        if hashes[f"{name}/{model}"] != expected:
            raise ValueError(f"Unexpected checkpoint for {name}")
    render_env = dict(os.environ)
    deps = workspace / "replay-tools/g1-egl"
    render_env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(deps), render_env.get("PYTHONPATH"))))
    libegl = deps / "usr/lib/x86_64-linux-gnu/libEGL.so.1"
    if libegl.is_file():
        render_env.setdefault("GLCONTEXT_LINUX_LIBEGL", str(libegl))
    subprocess.run([sys.executable, "-c",
                    "import moderngl; moderngl.create_standalone_context(backend='egl').release()"],
                   env=render_env, check=True)
    out = new_directory(args.output_dir, workspace / "runs/g1_pair_replay")
    save_json(out / "protocol.json", dict(input_sha256=hashes, seed=42, command_m_s=1.5,
                                         duration_s=args.duration_s, left="exp09", right="exp10",
                                         camera="heading (0.5s centered average) - 1.05 radians"))
    masters = {}
    for name, (model, _) in MODELS.items():
        mesh, feet = out / f"{name}_mesh.npz", out / f"{name}_feet.npz"
        subprocess.run([sys.executable, "-u", str(ROOT / "script/record_g1.py"),
                        "--checkpoint", str(inputs / name / model), "--speed", "1.5",
                        "--duration_s", str(args.duration_s), "--seed", "42", "--mesh-data",
                        "--output", str(mesh), "--foot-trace", str(feet)], check=True)
        with np.load(mesh) as data, np.load(feet) as trace:
            if (trace["terminated"] or len(trace["time_s"]) != frames or len(data["pos"]) != frames
                    or not np.isclose(data["fps"], 50) or not np.isfinite(data["pos"]).all()
                    or not np.isfinite(data["quat"]).all() or np.ptp(data["root"][:, :2], axis=0).max() == 0):
                raise RuntimeError(f"Check timing, motion or early termination for {name}")
        masters[name] = out / f"{name}_50fps.mp4"
        subprocess.run([sys.executable, "-u", str(ROOT / "script/render_g1_mesh.py"),
                        "--input", str(mesh), "--output", str(masters[name]), "--presentation"],
                       env=render_env, check=True)
    encode(out, masters, frames)
    print(f"Replay complete: {out}")


if __name__ == "__main__":
    main()
