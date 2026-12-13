"""Replay one G1 policy against the fixed and changing commands in the baseline protocol."""

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

from g1_baseline import configure_forward_replay, make_env
from gain_run import ROOT, launch, new_directory, positive_int, restore_configs, save_json


DURATION = 20.0
EXPERIMENT_09_RANKING = (
    ROOT / "runs/archive/g1/09-g1-joint-motion/seed42_20261213-025230/evaluation/ranking.json"
)
SCENARIOS = {
    **{f"steady_{speed:g}": ((0.0, speed, 0.0),) for speed in (0.5, 1.0, 2.0, 0.0, 0.25, 0.75, 1.5, 1.75)},
    "speed_changes": ((0.0, 0.5, 0.0), (5.0, 1.0, 0.0), (10.0, 2.0, 0.0), (15.0, 0.5, 0.0)),
    "start_stop": ((0.0, 0.0, 0.0), (5.0, 1.0, 0.0), (12.0, 0.0, 0.0)),
    "turn_left": ((0.0, 0.0, 0.6),), "turn_right": ((0.0, 0.0, -0.6),),
    "arc_left": ((0.0, 1.0, 0.5),), "arc_right": ((0.0, 1.0, -0.5),),
}


def replay(args, app, schedule):
    import numpy as np
    import torch
    from isaaclab.envs.mdp.commands import UniformVelocityCommand
    from isaaclab.managers import RewardTermCfg
    from g1_gain.evaluation import GaitMetrics
    from g1_gain.gait import foot_landings, foot_state
    from go2_gain.learning import GainRunner

    class ScheduledVelocity(UniformVelocityCommand):
        def _update_command(self):
            super()._update_command()
            elapsed_steps = self._env.episode_length_buf
            for start, speed, yaw in schedule:
                active = elapsed_steps >= round(start / self._env.step_dt)
                self.vel_command_b[active, 0] = speed
                self.vel_command_b[active, 2] = yaw

    def sample(env):
        robot = env.scene["robot"].data
        _, _, heading, feet, contacts, _, _ = foot_state(env)
        command = env.command_manager.get_command("base_velocity")
        env.extras["motion_state"] = torch.column_stack((
            command[:, 0], robot.root_lin_vel_b[:, :2], robot.root_pos_w[:, :2], heading,
            feet[:, :, :2].flatten(1), contacts, command[:, 2], robot.root_ang_vel_w[:, 2],
            feet[:, :, 2], robot.root_pos_w[:, 2],
        ))
        env.extras["motion_landings"] = foot_landings(env)
        return torch.zeros(env.num_envs, device=env.device)

    cfg, agent = restore_configs(args.checkpoint)
    configure_forward_replay(cfg, schedule[0][1], DURATION)
    cfg.commands.base_velocity.ranges.ang_vel_z = (schedule[0][2],) * 2
    if len(schedule) > 1:
        cfg.commands.base_velocity.class_type = ScheduledVelocity
    cfg.rewards.motion_sample = RewardTermCfg(func=sample, weight=1.0)
    env = make_env(args, cfg, agent)
    try:
        runner = GainRunner(env, agent, log_dir=None, device=args.device)
        runner.load(str(args.checkpoint), load_optimizer=False, map_location=args.device)
        policy = runner.get_inference_policy(device=args.device)
        obs = env.get_observations()
        dt = env.unwrapped.step_dt
        active = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
        fallen = torch.zeros_like(active)
        initial_xy = env.unwrapped.scene["robot"].data.root_pos_w[:, :2].clone()
        gait = GaitMetrics(env.num_envs, env.device, dt)
        samples, valid = [], []
        with torch.inference_mode():
            for _ in range(env.max_episode_length):
                if not app.is_running():
                    raise RuntimeError("Simulator closed during evaluation")
                obs, _, done, extras = env.step(policy(obs))
                state = extras["motion_state"]
                gait.update(state[:, 10:12].bool(), active, extras["motion_landings"])
                samples.append(state)
                valid.append(active.clone())
                fallen |= active & env.unwrapped.reset_terminated
                active &= ~done.bool()
                if not active.any():
                    break
        if active.any():
            raise RuntimeError("Evaluation did not terminate at the configured horizon")
        data = torch.stack(samples).cpu().numpy()
        valid = torch.stack(valid).cpu().numpy()
        steps = valid.sum(axis=0)
        fall_mask = fallen.cpu().numpy()
        error = data[:, :, 1] - data[:, :, 0]
        if not np.isfinite(data[valid]).all():
            raise RuntimeError("Non-finite samples in valid rollout data")
        command = np.empty((len(data), 2))
        for start, speed, yaw in schedule:
            command[round(start / dt):] = (speed, yaw)
        np.testing.assert_allclose(data[:, :, [0, 12]][valid], np.broadcast_to(command[:, None], (*valid.shape, 2))[valid])

        initial_xy = initial_xy.cpu().numpy()
        result = {
            "completed": int((~fall_mask).sum()), "falls": int(fall_mask.sum()),
            "mean_duration_s": float(steps.mean() * dt),
            "fall_times_s": (steps[fall_mask] * dt).tolist(),
            "vx_rmse_m_s": float(np.sqrt(np.mean(error[valid] ** 2, dtype=np.float64))),
            "yaw_rmse_rad_s": float(np.sqrt(np.mean((data[:, :, 13][valid] - data[:, :, 12][valid]) ** 2, dtype=np.float64))),
            "gait": gait.summary(int(valid.sum())),
        }
        result.update(trajectory_metrics(np, data, steps, dt, initial_xy, schedule))
        fields = ("command_vx", "body_vx", "body_vy", "world_x", "world_y", "heading",
                  "left_x", "left_y", "right_x", "right_y", "left_contact", "right_contact", "command_yaw", "yaw_rate",
                  "left_z", "right_z", "root_z")
        arrays = dict(samples=data, fields=fields, valid=valid, falls=fall_mask, dt=dt, initial_xy=initial_xy)
        return result, arrays
    finally:
        env.close()


def trajectory_metrics(np, data, steps, dt, initial_xy, schedule):
    from numpy.lib.stride_tricks import sliding_window_view

    final_xy = data[steps - 1, np.arange(len(steps)), 3:5]
    displacement = np.linalg.norm(final_xy - initial_xy, axis=1)
    phase_results = []
    for index, (start, speed, yaw) in enumerate(schedule):
        first = round(start / dt)
        end = round((schedule[index + 1][0] if index + 1 < len(schedule) else DURATION) / dt)
        reached = steps > first
        phase = {"start_s": start, "target_m_s": speed, "target_rad_s": yaw, "envs_started": int(reached.sum()),
                 "envs_reached_segment_end": int((steps >= end).sum())}
        response, overshoot, braking, drift = [], [], [], []
        crossings, left_landings, right_landings, stride_lengths, phase_displacement = [], [], [], [], []
        footfall_rates, alternating_touchdown_fraction = [], []
        for env_id in np.flatnonzero(reached):
            samples = data[first:min(end, steps[env_id]), env_id]
            before = data[first - 1, env_id, 3:5] if first else initial_xy[env_id]
            phase_displacement.append(float(np.linalg.norm(samples[-1, 3:5] - before)))
            after_warmup = samples[round(2.0 / dt):] if first == 0 else samples
            delta = after_warmup[:, 6:8] - after_warmup[:, 8:10]
            heading = after_warmup[:, 5]
            gap = delta[:, 0] * np.cos(heading) + delta[:, 1] * np.sin(heading)
            leaders = np.sign(gap[np.abs(gap) > 0.05])
            crossings.append(int(np.count_nonzero(np.diff(leaders))))
            left = np.flatnonzero(np.diff(samples[:, 10]) > 0) + 1
            right = np.flatnonzero(np.diff(samples[:, 11]) > 0) + 1
            left_landings.append(len(left))
            right_landings.append(len(right))
            footfall_rates.append((len(left) + len(right)) / (len(samples) * dt))
            ordered = sorted([(i, 6) for i in left] + [(i, 8) for i in right])
            pairs = [(a, side_a, b, side_b) for (a, side_a), (b, side_b) in zip(ordered, ordered[1:]) if a != b]
            alternating_touchdown_fraction.append(
                sum(side_a != side_b for _, side_a, _, side_b in pairs) / len(pairs) if pairs else None
            )
            for a, side_a, b, side_b in pairs:
                if side_a != side_b:
                    delta = samples[b, side_b:side_b + 2] - samples[a, side_a:side_a + 2]
                    stride_lengths.append(float(delta @ [np.cos(samples[b, 5]), np.sin(samples[b, 5])]))
            vx = samples[:, 1]
            window = round(0.5 / dt)
            if len(vx) >= window:
                in_band = np.abs(vx - speed) <= 0.1
                if speed == 0:
                    in_band = np.linalg.norm(samples[:, 1:3], axis=1) <= 0.1
                if yaw:
                    in_band &= np.abs(samples[:, 13] - yaw) <= 0.1
                hits = np.flatnonzero(sliding_window_view(in_band, window).all(axis=1))
                if len(hits):
                    settled = int(hits[0])
                    response.append((settled + 1) * dt)
                    if speed == 0 and first:
                        forward = np.array([np.cos(samples[0, 5]), np.sin(samples[0, 5])])
                        braking.append(float((samples[settled, 3:5] - before) @ forward))
                        if steps[env_id] >= end:
                            drift.append(float(np.linalg.norm(samples[-1, 3:5] - samples[settled, 3:5])))
            if index:
                sign = np.sign(speed - schedule[index - 1][1])
                overshoot.append(max(0.0, float(np.max(sign * (vx - speed)))))
        phase.update({"settled_envs": len(response), "response_time_s": response, "overshoot_m_s": overshoot,
                      "braking_distance_m": braking, "drift_after_settling_m": drift,
                      "lead_crossings_per_started_env": crossings, "left_touchdowns_per_env": left_landings,
                      "right_touchdowns_per_env": right_landings, "footfalls_hz_per_env": footfall_rates,
                      "mean_forward_step_length_m": float(np.mean(stride_lengths)) if stride_lengths else None,
                      "alternating_touchdown_fraction_per_env": alternating_touchdown_fraction,
                      "net_xy_displacement_m": phase_displacement})
        phase_results.append(phase)
    return {"net_xy_displacement_m": displacement.tolist(), "phases": phase_results}


def evaluate_batch(args, app, np, create_new_stage):
    from g1_motion_batch import QUICK, digest, discover, rank, write_json, write_table
    import torch

    def inspect(path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not all(value.isfinite().all().item() for value in checkpoint["model_state_dict"].values()):
            raise ValueError("Non-finite model state")
        return int(checkpoint["iter"])

    run = args.run_dir.resolve(strict=True)
    directory = (args.output_dir or run / "evaluation").expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    paths = sorted((ROOT / "src").rglob("*.py")) + [Path(__file__), Path(__file__).with_name("g1_motion_batch.py"),
                                                   Path(__file__).with_name("g1_baseline.py")]
    protocol = {"scenarios": SCENARIOS, "quick": QUICK, "top_k": args.top_k, "duration_s": DURATION,
                "num_envs": args.num_envs, "seed": args.seed, "device": args.device,
                "ranking": "worst completion, mean dense scene rank, original iteration, path",
                "error_metrics": {"stand": ["mean net displacement"], "straight": ["vx RMSE"],
                                  "turn": ["yaw RMSE", "mean net displacement"], "arc": ["vx RMSE", "yaw RMSE"],
                                  "start_stop": ["vx RMSE", "parking failure rate"]},
                "configuration_digest": {p.name: digest(p) for p in sorted((run / "params").glob("*")) if p.is_file()},
                "evaluation_source_digest": hashlib.sha256("".join(digest(p) for p in paths).encode()).hexdigest()}
    protocol["versions"] = {name: version(name) for name in ("isaaclab", "isaacsim", "torch", "rsl-rl-lib")}
    usd = os.environ.get("MOTION_RL_G1_USD")
    protocol["asset_override_sha256"] = digest(Path(usd).expanduser()) if usd else None
    cache_config = {key: value for key, value in protocol.items() if key != "top_k"}
    fingerprint = hashlib.sha256(json.dumps(cache_config, sort_keys=True).encode()).hexdigest()
    cache = directory / fingerprint
    cache.mkdir(exist_ok=True)
    candidates, rejected = discover(run, inspect)
    if not candidates:
        raise ValueError(f"No valid models in {run}: {rejected}")
    status_path = run / "training_status.json"
    baseline = load_baseline(args)
    report = {"protocol": protocol, "protocol_sha256": fingerprint, "rejected": rejected,
              "training_status": json.loads(status_path.read_text()) if status_path.is_file() else None,
              "candidates": candidates, "baseline": baseline}

    metadata_path = run / "run.json"
    if metadata_path.is_file() and json.loads(metadata_path.read_text(encoding="utf-8")).get("gait_refinement"):
        report["experiment_09"] = load_experiment_09(args)

    def replay_missing(candidate, names):
        directory = cache / candidate["sha256"]
        directory.mkdir(exist_ok=True)
        args.checkpoint = Path(candidate["path"])
        for name in names:
            if name in candidate["results"]:
                continue
            metrics = directory / f"{name}.json"
            trajectory = directory / f"{name}.npz"
            try:
                if metrics.is_file() and trajectory.is_file():
                    result = json.loads(metrics.read_text(encoding="utf-8"))
                else:
                    create_new_stage()
                    print(f"Evaluating {args.checkpoint.name} {name}", flush=True)
                    result, arrays = replay(args, app, SCENARIOS[name])
                    temp = trajectory.with_suffix(".tmp.npz")
                    np.savez_compressed(temp, **arrays)
                    temp.replace(trajectory)
                    write_json(metrics, result)
                candidate["results"][name] = result
                candidate["errors"].pop(name, None)
            except Exception as error:
                candidate["errors"][name] = f"{type(error).__name__}: {error}"
                print(f"Evaluation failed for {args.checkpoint.name} {name}: {error}", flush=True)
            write_json(cache / "ranking.json", report)

    for c in candidates:
        c.update(results={}, errors={})
    for c in candidates:
        replay_missing(c, QUICK)
    report["screening"] = rank(candidates, QUICK, args.num_envs)
    selected = {c["sha256"] for c in report["screening"][:args.top_k]}
    finalists = [c for c in candidates if c["sha256"] in selected]
    for c in finalists:
        replay_missing(c, SCENARIOS)
    report["final_ranking"] = rank(finalists, SCENARIOS, args.num_envs)
    report["final_model"] = next(iter(report["final_ranking"]), None)
    if "experiment_09" in report:
        comparison = report["experiment_09"]
        latest = next((c for c in candidates if any(Path(path).name == "latest.pt"
                                                     for path in (c["path"], *c["aliases"]))), None)
        if latest is None:
            latest = max(candidates, key=lambda c: c["iteration"])
        if latest["sha256"] not in selected:
            replay_missing(latest, SCENARIOS)
        best = report["final_model"]
        comparison["experiment_10_models"] = {
            label: {"sha256": row["sha256"], "path": row["path"], "results": row["results"]}
            for label, row in (
                ("best", next((c for c in candidates if best and c["sha256"] == best["sha256"]), None)),
                ("latest", latest),
            ) if row is not None
        }
    for c in candidates:
        c["baseline_deltas"] = {
            name: {"completion_rate": (new["completed"] - old["completed"]) / args.num_envs,
                   "vx_rmse_m_s": new["vx_rmse_m_s"] - old["vx_rmse_m_s"]}
            for name, old in baseline["results"].items() if (new := c["results"].get(name)) is not None
        }
    write_json(cache / "ranking.json", report)
    write_json(directory / "ranking.json", report)
    write_table(cache / "scenarios.csv", candidates)
    write_table(directory / "scenarios.csv", candidates)
    if not report["final_model"]:
        raise RuntimeError(f"No candidate has valid results for all final scenes. See {directory / 'ranking.json'}")


def load_experiment_09(args):
    if not EXPERIMENT_09_RANKING.is_file():
        return {"status": "archived experiment 09 ranking missing", "results": {}}
    archive = json.loads(EXPERIMENT_09_RANKING.read_text(encoding="utf-8"))
    protocol = archive["protocol"]
    if (protocol["seed"], protocol["num_envs"], protocol["duration_s"], protocol["scenarios"]) != (
            args.seed, args.num_envs, DURATION, json.loads(json.dumps(SCENARIOS))):
        return {"status": "different replay conditions", "results": {}}
    model = archive["final_model"]
    row = next(c for c in archive["candidates"] if c["sha256"] == model["sha256"])
    return {"status": "archived", "path": str(EXPERIMENT_09_RANKING), "model": model, "results": row["results"]}


def load_baseline(args):
    if (args.num_envs, args.seed) != (32, 42):
        return {"status": "different replay conditions", "results": {}}
    relative = Path("runs/g1_standard_eval_20261213/results/summary.json")
    workspace = os.environ.get("MOTION_RL_WORKSPACE")
    roots = ([Path(workspace).expanduser()] if workspace else []) + [ROOT, ROOT.parents[1]]
    fallback = {"status": "published 2.0 m/s baseline", "results": {
        "steady_2": {"completed": 32, "vx_rmse_m_s": 0.2915750301905365},
    }}
    for root in roots:
        path = root / relative
        if path.is_file():
            summary = json.loads(path.read_text(encoding="utf-8"))
            if (summary["num_envs"], summary["seed"], summary["duration_s"]) == (32, 42, DURATION):
                return {"status": "archived", "path": str(path), "sha256": summary["checkpoint_sha256"],
                        "results": {name: {key: result[key] for key in ("completed", "vx_rmse_m_s")}
                                    for name, result in summary["results"].items()}}
    return fallback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--run-dir", type=Path)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--num_envs", default=32, type=positive_int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scenario", action="append", choices=SCENARIOS)
    parser.add_argument("--top-k", default=5, type=positive_int)
    args = parser.parse_args()
    args.headless = True
    if args.checkpoint and not args.output_dir:
        parser.error("--checkpoint requires --output_dir")
    if args.run_dir and args.scenario:
        parser.error("--scenario applies to a single --checkpoint")
    launcher = launch(args)
    try:
        import isaaclab_tasks  # noqa: F401 - register the task
        import numpy as np
        from isaacsim.core.utils.stage import create_new_stage

        if args.run_dir:
            return evaluate_batch(args, launcher.app, np, create_new_stage)
        args.checkpoint = args.checkpoint.resolve(strict=True)
        directory = new_directory(args.output_dir, args.output_dir.parent)
        selected = list(dict.fromkeys(args.scenario or SCENARIOS))
        summary = {"checkpoint": str(args.checkpoint),
                   "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                   "seed": args.seed, "num_envs": args.num_envs, "duration_s": DURATION,
                   "requested_scenarios": selected, "results": {}}
        for index, name in enumerate(selected):
            if index:
                create_new_stage()
            print(f"Evaluating {name}: {SCENARIOS[name]}", flush=True)
            result, arrays = replay(args, launcher.app, SCENARIOS[name])
            np.savez_compressed(directory / f"{name}.npz", **arrays)
            summary["results"][name] = result
            save_json(directory / "summary.json", summary)
            print(f"Completed {name}: {result['completed']}/{args.num_envs}, RMSE {result['vx_rmse_m_s']:.4f}")
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
