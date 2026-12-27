"""Train or replay the G1 flat-ground full-joint gain policy."""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

from g1_gain import SPEEDS, iteration
from gain_run import ROOT, new_directory, positive_int, save_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_g1(*args):
    subprocess.run([sys.executable, "-u", str(ROOT / "script/g1_gain.py"), *map(str, args)], check=True)


def validate_files(checkpoint):
    params = checkpoint.parent / "params"
    cfg = read_json(params / "agent.json")
    if (cfg["policy"]["position_dim"], cfg["policy"]["gain_dim"]) != (37, 74):
        raise ValueError(f"Expected 37 position and 74 gain actions in {params / 'agent.json'}")
    (params / "env.pkl").stat()


def copy_starting_checkpoint(checkpoint, output):
    validate_files(checkpoint)
    start = output / "starting_checkpoint"
    (start / "params").mkdir(parents=True)
    shutil.copy2(checkpoint, start / checkpoint.name)
    for name in ("agent.json", "env.pkl"):
        shutil.copy2(checkpoint.parent / "params" / name, start / "params" / name)
    for extra in (checkpoint.parent / "run.json", checkpoint.parent / "params/env.yaml"):
        if extra.is_file():
            shutil.copy2(extra, start / extra.relative_to(checkpoint.parent))
    return start / checkpoint.name


def score(candidate):
    results = candidate["results"]
    counts = [row["completed"] for row in results]
    rmse = sum(row["vx_rmse_m_s"] for row in results) / len(results)
    return (-min(counts), -sum(counts), rmse, iteration(Path(candidate["checkpoint"])))


def write_statistics(output, summary, expected_paths, start):
    candidates = summary["candidates"]
    paths = {Path(candidate["checkpoint"]) for candidate in candidates}
    if paths != set(expected_paths) or len(candidates) != len(paths):
        raise RuntimeError("Replay candidates differ from requested checkpoints")
    for candidate in candidates:
        if tuple(row["speed_m_s"] for row in candidate["results"]) != SPEEDS:
            raise RuntimeError(f"Missing replay speeds for {candidate['checkpoint']}")
        for row in candidate["results"]:
            if not math.isfinite(row["vx_rmse_m_s"]):
                raise RuntimeError(f"Nonfinite replay RMSE for {candidate['checkpoint']}")
            if not (output / "evaluation" / row["foot_trajectory"]["file"]).is_file():
                raise FileNotFoundError(row["foot_trajectory"]["file"])

    ranked = sorted(
        (candidate for candidate in candidates if Path(candidate["checkpoint"]) != start), key=score
    )
    selected = {"best": ranked[0], "final": max(ranked, key=lambda c: iteration(Path(c["checkpoint"])))}
    if start is not None:
        selected["start"] = next(candidate for candidate in candidates if Path(candidate["checkpoint"]) == start)
    save_json(output / "ranking.json", {"candidates": ranked, "selected": selected})
    columns = [
        "selection", "rank", "model", "iteration", "ppo_updates", "speed_m_s", "completed", "envs", "falls",
        "mean_duration_s", "vx_rmse_m_s", "left_crossings", "right_crossings",
        "envs_crossing_both_directions", "foot_trajectory",
    ]
    ranks = {candidate["checkpoint"]: rank for rank, candidate in enumerate(ranked, start=1)}

    def write_rows(filename, rows):
        with (output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            for label, candidate in rows:
                model = Path(candidate["checkpoint"])
                step = iteration(model)
                for row in candidate["results"]:
                    trace = row["foot_trajectory"]
                    writer.writerow([
                        label, ranks.get(candidate["checkpoint"]), model.name, step, step + 1,
                        row["speed_m_s"], row["completed"], summary["num_envs"], row["falls"],
                        row["mean_duration_s"], row["vx_rmse_m_s"], trace["left_crossings"],
                        trace["right_crossings"], trace["envs_with_crossings_in_both_directions"],
                        Path("evaluation") / trace["file"],
                    ])

    write_rows("checkpoints.csv", [("candidate", candidate) for candidate in ranked])
    write_rows("selected.csv", selected.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resume", type=Path, help="Original full-gain checkpoint with adjacent params.")
    mode.add_argument("--from-scratch", action="store_true", help="Run a new matched-layout full-gain training.")
    mode.add_argument("--evaluate-run", type=Path, help="Replay existing complete or partial full-gain run.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, help="Training seed override; otherwise inherit or use 42.")
    parser.add_argument("--num-envs", type=positive_int, help="Training env override; otherwise inherit or use 2048.")
    parser.add_argument("--max-iterations", type=positive_int, help="Total PPO updates; defaults to 3000.")
    parser.add_argument("--eval-envs", type=positive_int, default=32)
    parser.add_argument("--eval-seed", type=int, default=42)
    args = parser.parse_args()
    budget = args.max_iterations or 3000
    original = args.resume.expanduser().resolve(strict=True) if args.resume is not None else None
    if original is not None:
        if iteration(original) + 1 >= budget:
            parser.error("The update budget must exceed the restored checkpoint's completed updates.")
        validate_files(original)
    run = None
    if args.evaluate_run:
        if any(value is not None for value in (args.seed, args.num_envs, args.max_iterations)):
            parser.error("--evaluate-run only accepts evaluation options")
        run = args.evaluate_run.expanduser().resolve(strict=True)
        validate_files(list_checkpoints(run)[0])

    workspace = Path(os.environ.get("MOTION_RL_WORKSPACE", "/root/autodl-tmp/motion_ws"))
    output = new_directory(args.output_dir, workspace / "runs/g1_full_gain_replay")
    print(f"Full-gain output: {output}", flush=True)
    start = copy_starting_checkpoint(original, output) if original is not None else None
    save_json(output / "protocol.json", {
        "git_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "mode": "evaluate" if run is not None else "resume" if start is not None else "from-scratch",
        "original_checkpoint": str(original) if original else None,
        "original_checkpoint_sha256": hashlib.sha256(start.read_bytes()).hexdigest() if start else None,
        "input_run": str(run) if run is not None else None,
        "total_training_updates": budget if run is None else None,
        "device": args.device, "eval_seed": args.eval_seed, "eval_envs": args.eval_envs,
        "speeds_m_s": SPEEDS, "duration_s": 20.0,
    })
    if run is None:
        run = output / "train"
        training_mode = ["--resume", start] if start else ["--gain-scope", "full"]
        options = ["--seed", args.seed] if args.seed is not None else []
        if args.num_envs is not None:
            options.extend(("--num_envs", args.num_envs))
        run_g1("train", *training_mode, "--require-full-gain", *options, "--device", args.device,
               "--max_iterations", budget, "--output_dir", run)
        if not (run / f"model_{budget - 1}.pt").is_file():
            raise FileNotFoundError(f"Missing expected final checkpoint in {run}")
    checkpoints = list_checkpoints(run)
    validate_files(checkpoints[0])
    if start:
        checkpoints.insert(0, start)
    evaluation = output / "evaluation"
    run_g1("evaluate", "--checkpoint", *checkpoints, "--capture-foot-trajectories", "--require-full-gain",
           "--seed", args.eval_seed, "--num_envs", args.eval_envs, "--device", args.device,
           "--output_dir", evaluation)
    write_statistics(output, read_json(evaluation / "summary.json"), checkpoints, start)
    print(f"Replay statistics: {output / 'selected.csv'}", flush=True)


def list_checkpoints(run):
    checkpoints = sorted(run.glob("model_*.pt"), key=iteration)
    if not checkpoints:
        raise FileNotFoundError(f"No model_<iteration>.pt in {run}")
    return checkpoints


if __name__ == "__main__":
    main()
