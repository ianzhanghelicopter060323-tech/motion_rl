"""Train Go2 from scratch, with fixed-speed evaluations and one recovery branch."""

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

from gain_run import ROOT, new_directory, positive_float, positive_int, save_json


MAX_ITERATIONS = 3000
SPEEDS = (1.0, 2.0)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path,
                        help="Validated checkpoint used only to set evaluation thresholds.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max_iterations", type=positive_int, default=MAX_ITERATIONS)
    parser.add_argument("--eval-interval", type=positive_int, default=100, help="PPO updates between evaluations.")
    parser.add_argument("--patience", type=positive_int, default=3, help="Consecutive regressions that stop a branch.")
    parser.add_argument("--rmse-margin", type=positive_float, default=0.10, help="Relative RMSE allowance per speed.")
    parser.add_argument("--power-regression", type=positive_float, default=0.10, help="Relative power score increase treated as degradation.")
    parser.add_argument("--num_envs", type=positive_int, help="Training environment count (default: 2048).")
    parser.add_argument("--seed", type=int, default=42, help="Shared training and evaluation seed.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.max_iterations > MAX_ITERATIONS:
        parser.error(f"--max_iterations cannot exceed {MAX_ITERATIONS} per branch.")
    return args


def checkpoint_iteration(checkpoint):
    if checkpoint is None:
        return -1
    match = re.fullmatch(r"model_(\d+)\.pt", checkpoint.name)
    if not match or not checkpoint.is_file():
        raise ValueError(f"Expected an existing model_<iteration>.pt: {checkpoint}")
    return int(match[1])


def run_logged(script, flags, log):
    print(f"{script} → {log}", flush=True)
    with log.open("w", encoding="utf-8") as output:
        try:
            subprocess.run(
                [sys.executable, "-u", str(ROOT / "script" / script), *map(str, flags)],
                stdout=output, stderr=subprocess.STDOUT, check=True,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"{script} exited with status {error.returncode}. See {log}") from error


def train_segment(args, checkpoint, stop, directory):
    directory.parent.mkdir(parents=True, exist_ok=True)
    flags = [
        "--headless", "--device", args.device, "--seed", args.seed,
        "--max_iterations", stop + 1, "--log_dir", directory,
        "--entropy-coef", 0,
    ]
    if checkpoint is not None:
        flags.extend(("--resume", checkpoint))
    if args.num_envs is not None:
        flags.extend(("--num_envs", args.num_envs))
    log = directory.with_suffix(".log")
    run_logged("train_gain.py", flags, log)
    model = directory / f"model_{stop}.pt"
    if not model.is_file() or not model.stat().st_size:
        raise RuntimeError(f"Missing final checkpoint {model}. See {log}")
    return model


def evaluate(args, checkpoint, directory):
    log = directory.with_suffix(".log")
    run_logged("evaluate_gain.py", [
        "--headless", "--device", args.device, "--checkpoint", checkpoint,
        "--num_envs", 32, "--seed", args.seed, "--duration_s", 20,
        "--speeds", *SPEEDS, "--output_dir", directory,
    ], log)
    summary = directory / "summary.json"
    if not summary.is_file():
        raise RuntimeError(f"Missing {summary}. See {log}")
    results = json.loads(summary.read_text())["results"]
    by_speed = {row["command_m_s"]: row for row in results}
    if len(results) != len(SPEEDS) or set(by_speed) != set(SPEEDS):
        raise ValueError(f"Unexpected evaluation speeds in {summary}")
    for row in by_speed.values():
        if row["num_envs"] != 32 or any(
            not math.isfinite(row[key]) or row[key] < 0
            for key in ("speed_rmse_m_s", "mean_abs_torque_nm", "mean_joint_power_w")
        ):
            raise ValueError(f"Invalid evaluation metrics in {summary}")
    return by_speed


def rank(results, reference, rmse_margin):
    rows = [(results[speed], reference[speed]) for speed in SPEEDS]
    if any(row["completed"] != row["num_envs"] or
           row["speed_rmse_m_s"] > base["speed_rmse_m_s"] * (1 + rmse_margin)
           for row, base in rows):
        return None
    power = sum(row["mean_joint_power_w"] / base["mean_joint_power_w"] for row, base in rows) / len(rows)
    rmse = sum(row["speed_rmse_m_s"] for row, _ in rows) / len(rows)
    return power, rmse


def persist(path, data):
    temporary = path.with_suffix(".tmp")
    save_json(temporary, data)
    temporary.replace(path)


def run(args):
    args.reference = args.reference.expanduser().resolve()
    checkpoint_iteration(args.reference)

    output = new_directory(args.output_dir, ROOT / "runs" / "go2_branches")
    reference_dir = output / "reference"
    reference = evaluate(args, args.reference, reference_dir)
    if any(row["completed"] != row["num_envs"] or row["mean_joint_power_w"] <= 0
           for row in reference.values()):
        raise ValueError("The fixed reference needs full completion and positive power at both speeds.")

    state = {
        "reference": str(args.reference), "reference_summary": str(reference_dir / "summary.json"),
        "seed": args.seed, "max_iterations": args.max_iterations, "eval_interval": args.eval_interval,
        "rmse_margin": args.rmse_margin, "power_regression": args.power_regression, "patience": args.patience,
        "ppo_updates": 0, "best": None, "branches": [],
    }
    state_path = output / "progress.json"

    def assess(checkpoint, directory, metrics):
        score = rank(metrics, reference, args.rmse_margin)
        result = {
            "checkpoint": str(checkpoint), "summary": str(directory / "summary.json"),
            "score": score, "results": metrics,
        }
        best = state["best"]
        if score is not None and (best is None or score < best["score"]):
            state["best"] = result
            persist(output / "best.json", result)
            print(f"Best checkpoint: {checkpoint} (relative power {score[0]:.4f})", flush=True)
        return result

    start = None
    for name in ("main", "recovery"):
        checkpoint = start
        iteration = checkpoint_iteration(checkpoint)
        branch = {"name": name, "start": str(checkpoint) if checkpoint else None, "evaluations": [], "status": "training"}
        state["branches"].append(branch)
        persist(state_path, state)
        regressions = 0
        while iteration + 1 < args.max_iterations:
            stop = min(iteration + args.eval_interval, args.max_iterations - 1)
            directory = output / name / f"to_{stop:04d}"
            checkpoint = train_segment(args, checkpoint, stop, directory)
            state["ppo_updates"] += stop - iteration
            iteration = stop
            branch["latest"] = str(checkpoint)
            persist(state_path, state)

            eval_dir = directory / "eval"
            result = assess(checkpoint, eval_dir, evaluate(args, checkpoint, eval_dir))
            branch["evaluations"].append(result)
            best = state["best"]
            degraded = best is not None and (
                result["score"] is None or result["score"][0] > best["score"][0] * (1 + args.power_regression)
            )
            regressions = regressions + 1 if degraded else 0
            persist(state_path, state)
            if regressions >= args.patience:
                break

        branch["status"] = "paused_for_regression" if regressions >= args.patience else "budget_reached"
        persist(state_path, state)
        print(f"{name}: {branch['status']}", flush=True)
        if name == "recovery" or branch["status"] == "budget_reached":
            break
        start = Path(state["best"]["checkpoint"])
        if checkpoint_iteration(start) + 1 >= args.max_iterations:
            break
    print(f"Run summary: {state_path}", flush=True)


if __name__ == "__main__":
    run(parse_args())
