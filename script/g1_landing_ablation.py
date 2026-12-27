"""Train and evaluate the matched G1 phase experiments from scratch."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from g1_gain import SPEEDS, iteration
from gain_run import ROOT, new_directory, positive_int, save_json

GROUPS = (("weight_0", "0"), ("weight_0.06", "0.06"))


def run_g1(*args):
    subprocess.run([sys.executable, "-u", str(ROOT / "script/g1_gain.py"), *map(str, args)], check=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def selection_key(candidate):
    results = candidate["results"]
    return (-min(result["completed"] for result in results),
            -sum(result["completed"] for result in results),
            sum(result["vx_rmse_m_s"] for result in results) / len(results),
            iteration(Path(candidate["checkpoint"])))


def verify_pair(directory):
    records = []
    for label, weight in GROUPS:
        run = directory / label / "train"
        config = read_json(run / "run.json")
        expected = {"gait": "phase", "resume": None, "phase_contact_reduction": "sum",
                    "phase_contact_weight": 0.18, "swing_clearance_target_m": 0.08,
                    "foot_progression_weight": float(weight)}
        if any(config.get(key) != value for key, value in expected.items()):
            raise RuntimeError(f"Unexpected effective training configuration in {run}")
        del config["foot_progression_weight"]
        records.append((config, read_json(run / "params/agent.json")))
    if records[0] != records[1]:
        raise RuntimeError("The runs differ in recorded training or PPO settings")


def write_comparison(directory, summaries):
    selection = {}
    with (directory / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["foot_progression_weight", "selection", "checkpoint", "speed_m_s",
                         "completed", "envs", "vx_rmse_m_s", "left_crossings", "right_crossings",
                         "envs_crossing_both_directions", "foot_trajectory"])
        for label, weight in GROUPS:
            summary = summaries[label]
            candidates = summary["candidates"]
            best = min(candidates, key=selection_key)
            final = max(candidates, key=lambda c: iteration(Path(c["checkpoint"])))
            selection[label] = {"best": best, "final": final}
            for category, candidate in (("best", best), ("final", final)):
                for result in candidate["results"]:
                    trace = result["foot_trajectory"]
                    writer.writerow([
                        weight, category, candidate["checkpoint"], result["speed_m_s"],
                        result["completed"], summary["num_envs"], result["vx_rmse_m_s"],
                        trace["left_crossings"], trace["right_crossings"],
                        trace["envs_with_crossings_in_both_directions"],
                        Path(label) / "evaluation" / trace["file"],
                    ])
    save_json(directory / "comparison.json", selection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-envs", type=positive_int, default=2048)
    parser.add_argument("--max-iterations", type=positive_int, default=3000)
    parser.add_argument("--eval-envs", type=positive_int, default=32)
    args = parser.parse_args()

    workspace = Path(os.environ.get("MOTION_RL_WORKSPACE", "/root/autodl-tmp/motion_ws"))
    directory = new_directory(args.output_dir, workspace / "runs/g1_landing_ablation")
    print(f"Ablation output: {directory}", flush=True)
    save_json(directory / "protocol.json", {
        "git_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "seed": args.seed, "training_envs": args.num_envs, "training_updates": args.max_iterations,
        "device": args.device, "foot_progression_weights": [float(weight) for _, weight in GROUPS],
        "evaluation_envs": args.eval_envs, "speeds_m_s": SPEEDS, "duration_s": 20.0,
        "checkpoint_selection": ["highest minimum completion", "highest total completion",
                                 "lowest mean forward RMSE", "earliest checkpoint"],
    })
    for label, weight in GROUPS:
        run_g1("train", "--gait", "phase", "--foot-progression-weight", weight,
               "--seed", args.seed, "--device", args.device, "--num_envs", args.num_envs,
               "--max_iterations", args.max_iterations, "--output_dir", directory / label / "train")

    verify_pair(directory)
    summaries = {}
    for label, _ in GROUPS:
        run = directory / label / "train"
        evaluation = directory / label / "evaluation"
        checkpoints = sorted(run.glob("model_*.pt"), key=iteration)
        if not checkpoints:
            raise RuntimeError(f"No checkpoints produced in {run}")
        run_g1("evaluate", "--checkpoint", *checkpoints, "--capture-foot-trajectories",
               "--seed", args.seed, "--device", args.device, "--num_envs", args.eval_envs,
               "--output_dir", evaluation)
        summary = read_json(evaluation / "summary.json")
        if len(summary["candidates"]) != len(checkpoints) or any(
            tuple(result["speed_m_s"] for result in candidate["results"]) != SPEEDS
            or any(not math.isfinite(result["vx_rmse_m_s"]) for result in candidate["results"])
            for candidate in summary["candidates"]
        ):
            raise RuntimeError(f"Incomplete evaluation: {evaluation}")
        summaries[label] = summary
    write_comparison(directory, summaries)
    print(f"Comparison: {directory / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
