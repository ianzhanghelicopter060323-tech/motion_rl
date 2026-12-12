"""Checkpoint discovery, reusable evaluation results, and deterministic ranking."""

import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean


QUICK = ("steady_0", "steady_0.5", "steady_1", "steady_2")
BACKUPS = ("latest.pt", "best_train.pt", "best_tracking.pt")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def discover(run, inspect):
    checkpoints, rejected = {}, []
    files = sorted((p for p in run.glob("*.pt") if re.fullmatch(r"model_\d+\.pt", p.name) or p.name in BACKUPS),
                   key=lambda p: (not p.name.startswith("model_"), p.name))
    for path in files:
        try:
            fingerprint = digest(path)
            if fingerprint not in checkpoints:
                iteration = inspect(path)
                if re.fullmatch(r"model_\d+\.pt", path.name) and int(path.stem.removeprefix("model_")) != iteration:
                    raise ValueError("Filename iteration does not match saved iteration")
                checkpoints[fingerprint] = {"path": str(path), "sha256": fingerprint, "iteration": iteration,
                                            "updates": iteration + 1, "aliases": []}
            else:
                checkpoints[fingerprint]["aliases"].append(str(path))
        except Exception as error:
            rejected.append({"path": str(path), "error": str(error)})
    return sorted(checkpoints.values(), key=lambda c: (c["iteration"], c["path"])), rejected


def errors(name, result, num_envs):
    vx, yaw = result["vx_rmse_m_s"], result["yaw_rmse_rad_s"]
    if name == "steady_0":
        return (mean(result["net_xy_displacement_m"]),)
    if name.startswith("turn_"):
        return (yaw, mean(result["net_xy_displacement_m"]))
    if name.startswith("arc_"):
        return vx, yaw
    if name == "start_stop":
        stop = result["phases"][-1]
        return vx, 1 - stop["settled_envs"] / num_envs
    return (vx,)


def rank(candidates, scenarios, num_envs):
    eligible = [c for c in candidates if all(name in c["results"] for name in scenarios)]
    if not eligible:
        return []
    scene_ranks = {c["sha256"]: [] for c in eligible}
    for name in scenarios:
        metrics = {c["sha256"]: errors(name, c["results"][name], num_envs) for c in eligible}
        complete = {c["sha256"]: c["results"][name]["completed"] for c in eligible}
        places = []
        for i in range(len(next(iter(metrics.values())))):
            # Completion takes precedence within each scene as well as globally.
            values = {h: (-complete[h], vector[i]) for h, vector in metrics.items()}
            ordered = sorted(set(values.values()))
            places.append({h: ordered.index(value) + 1 for h, value in values.items()})
        for h in metrics:
            scene_ranks[h].append(mean(p[h] for p in places))
    scored = [{"sha256": c["sha256"], "path": c["path"], "iteration": c["iteration"],
               "worst_completion": min(c["results"][n]["completed"] for n in scenarios) / num_envs,
               "mean_error_rank": mean(scene_ranks[c["sha256"]])} for c in eligible]
    return sorted(scored, key=lambda c: (-c["worst_completion"], c["mean_error_rank"], c["iteration"], c["path"]))


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_table(path, candidates):
    fields = ("checkpoint", "sha256", "iteration", "scenario", "completed", "falls", "mean_duration_s",
              "vx_rmse_m_s", "yaw_rmse_rad_s", "mean_displacement_m", "stop_successes", "error")
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for candidate in candidates:
            model = dict(checkpoint=candidate["path"], sha256=candidate["sha256"], iteration=candidate["iteration"])
            for name, stats in candidate["results"].items():
                writer.writerow(dict(model, scenario=name, **{key: stats[key] for key in fields[4:9]},
                                     mean_displacement_m=mean(stats["net_xy_displacement_m"]),
                                     stop_successes=stats["phases"][-1]["settled_envs"] if name == "start_stop" else ""))
            for name, error in candidate.get("errors", {}).items():
                writer.writerow(dict(model, scenario=name, error=error))


def backtest(run, rules):
    from g1_gain.monitor import MotionMonitor, confirm_review

    series = run / "motion_metrics.jsonl"
    ranking_path = run / "evaluation" / "ranking.json"
    if not series.is_file() or not ranking_path.is_file():
        return {"run": str(run), "status": "unknown", "reason": "missing comparable rollout metrics or independent evaluation"}
    rows = [json.loads(line) for line in series.read_text().splitlines() if line]
    ranking = json.loads(ranking_path.read_text())
    if not rows:
        return {"run": str(run), "status": "unknown", "reason": "empty training history"}
    replayed = MotionMonitor(rules)
    reviews_path = run / "reviews.jsonl"
    reviews = [json.loads(line) for line in reviews_path.read_text().splitlines() if line] if reviews_path.is_file() else []
    review_by_trigger = {(r["updates"], r["trigger"]): r for r in reviews}
    candidates = []
    for row in rows:
        trigger, _ = replayed.update(row)
        if trigger:
            review = review_by_trigger.get((row["updates"], trigger))
            if review:
                review = dict(review, confirmed=None)
                result_path = run / "reviews" / str(row["updates"]) / "results" / "summary.json"
                if result_path.is_file():
                    try:
                        independent = json.loads(result_path.read_text())
                        review["confirmed"] = confirm_review(independent, independent["num_envs"],
                                                             rules.max_tracking_error, trigger)
                    except (KeyError, ValueError, OSError):
                        pass
            candidates.append({"updates": row["updates"], "trigger": trigger, "review": review})
    confirmed = next((c for c in candidates if (c["review"] or {}).get("confirmed") is True), None)
    if any(c["review"] is None or c["review"]["confirmed"] is None for c in candidates
           if confirmed is None or c["updates"] < confirmed["updates"]):
        return {"run": str(run), "status": "unknown", "reason": "candidate lacks independent review", "triggers": candidates}
    final = ranking["final_model"]
    if not final or (ranking["training_status"] or {}).get("status") != "completed" or rows[0]["updates"] != 1:
        return {"run": str(run), "status": "unknown", "reason": "full training and final ranking required", "triggers": candidates}
    cutoff = confirmed["updates"] if confirmed else rows[-1]["updates"]
    num_envs = ranking["protocol"]["num_envs"]
    outstanding = [c for c in ranking["candidates"] if all(
        name in c["results"] and c["results"][name]["completed"] == num_envs
        and c["results"][name]["vx_rmse_m_s"] <= rules.max_tracking_error for name in QUICK)]
    lost = sum(c["updates"] > cutoff for c in outstanding)
    seconds = sum(r["iteration_time_s"] for r in rows)
    saved = sum(r["iteration_time_s"] for r in rows if r["updates"] > cutoff)
    review_seconds = sum((c["review"] or {}).get("review_time_s", 0) for c in candidates if c["updates"] <= cutoff)
    return {"run": str(run), "status": "scored", "triggers": candidates, "stop_updates": cutoff,
            "screening_excellent_models": len(outstanding), "excellent_models_lost": lost,
            "best_preserved": final["iteration"] + 1 <= cutoff,
            "training_time_s": seconds, "review_time_s": review_seconds, "net_time_saved_s": saved - review_seconds}
