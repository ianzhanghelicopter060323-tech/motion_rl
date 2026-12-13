"""Replay one G1 policy against the fixed and changing commands in the baseline protocol."""

import argparse
import hashlib
from pathlib import Path

from g1_baseline import configure_forward_replay, make_env
from gain_run import launch, new_directory, positive_int, restore_configs, save_json


DURATION = 20.0
SCENARIOS = {
    **{f"steady_{speed:g}": ((0.0, speed),) for speed in (0.5, 1.0, 2.0, 0.0, 0.25, 0.75, 1.5, 1.75)},
    "speed_changes": ((0.0, 0.5), (5.0, 1.0), (10.0, 2.0), (15.0, 0.5)),
    "start_stop": ((0.0, 0.0), (5.0, 1.0), (12.0, 0.0)),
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
            for start, speed in schedule:
                self.vel_command_b[elapsed_steps >= round(start / self._env.step_dt), 0] = speed

    def sample(env):
        robot = env.scene["robot"].data
        _, _, heading, feet, contacts, command, _ = foot_state(env)
        env.extras["motion_state"] = torch.column_stack((
            command[:, 0], robot.root_lin_vel_b[:, :2], robot.root_pos_w[:, :2], heading,
            feet[:, :, :2].flatten(1), contacts,
        ))
        env.extras["motion_landings"] = foot_landings(env)
        return torch.zeros(env.num_envs, device=env.device)

    cfg, agent = restore_configs(args.checkpoint)
    configure_forward_replay(cfg, schedule[0][1], DURATION)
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
        positions = [env.unwrapped.scene["robot"].data.root_pos_w[:, :2].clone()]
        gait = GaitMetrics(env.num_envs, env.device, dt)
        samples, valid = [], []
        with torch.inference_mode():
            for _ in range(env.max_episode_length):
                if not app.is_running():
                    raise RuntimeError("Simulator closed during evaluation")
                obs, _, done, extras = env.step(policy(obs))
                state = extras["motion_state"]
                gait.update(state[:, -2:].bool(), active, extras["motion_landings"])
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
        command = np.full(len(data), schedule[0][1])
        for start, speed in schedule:
            command[round(start / dt):] = speed
        np.testing.assert_allclose(data[:, :, 0][valid], np.broadcast_to(command[:, None], valid.shape)[valid])

        initial_xy = positions[0].cpu().numpy()
        result = {
            "completed": int((~fall_mask).sum()), "falls": int(fall_mask.sum()),
            "mean_duration_s": float(steps.mean() * dt),
            "fall_times_s": (steps[fall_mask] * dt).tolist(),
            "vx_rmse_m_s": float(np.sqrt(np.mean(error[valid] ** 2, dtype=np.float64))),
            "gait": gait.summary(int(valid.sum())),
        }
        result.update(trajectory_metrics(np, data, steps, dt, initial_xy, schedule))
        fields = ("command_vx", "body_vx", "body_vy", "world_x", "world_y", "heading",
                  "left_x", "left_y", "right_x", "right_y", "left_contact", "right_contact")
        arrays = dict(samples=data, fields=fields, valid=valid, falls=fall_mask, dt=dt, initial_xy=initial_xy)
        return result, arrays
    finally:
        env.close()


def trajectory_metrics(np, data, steps, dt, initial_xy, schedule):
    from numpy.lib.stride_tricks import sliding_window_view

    final_xy = data[steps - 1, np.arange(len(steps)), 3:5]
    displacement = np.linalg.norm(final_xy - initial_xy, axis=1)
    phase_results = []
    for index, (start, speed) in enumerate(schedule):
        first = round(start / dt)
        end = round((schedule[index + 1][0] if index + 1 < len(schedule) else DURATION) / dt)
        reached = steps > first
        phase = {"start_s": start, "target_m_s": speed, "envs_started": int(reached.sum()),
                 "envs_reached_segment_end": int((steps >= end).sum())}
        response, overshoot, braking, drift = [], [], [], []
        crossings, left_landings, right_landings = [], [], []
        for env_id in np.flatnonzero(reached):
            samples = data[first:min(end, steps[env_id]), env_id]
            before = data[first - 1, env_id, 3:5] if first else initial_xy[env_id]
            after_warmup = samples[round(2.0 / dt):] if first == 0 else samples
            delta = after_warmup[:, 6:8] - after_warmup[:, 8:10]
            heading = after_warmup[:, 5]
            gap = delta[:, 0] * np.cos(heading) + delta[:, 1] * np.sin(heading)
            leaders = np.sign(gap[np.abs(gap) > 0.05])
            crossings.append(int(np.count_nonzero(np.diff(leaders))))
            left_landings.append(int(np.count_nonzero(np.diff(samples[:, 10]) > 0)))
            right_landings.append(int(np.count_nonzero(np.diff(samples[:, 11]) > 0)))
            vx = samples[:, 1]
            window = round(0.5 / dt)
            if len(vx) >= window:
                in_band = np.abs(vx - speed) <= 0.1
                if speed == 0:
                    in_band = np.linalg.norm(samples[:, 1:3], axis=1) <= 0.1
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
                      "right_touchdowns_per_env": right_landings})
        phase_results.append(phase)
    return {"net_xy_displacement_m": displacement.tolist(), "phases": phase_results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--num_envs", default=32, type=positive_int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scenario", action="append", choices=SCENARIOS)
    args = parser.parse_args()
    args.headless = True
    args.checkpoint = args.checkpoint.resolve(strict=True)
    directory = new_directory(args.output_dir, args.output_dir.parent)
    launcher = launch(args)
    try:
        import isaaclab_tasks  # noqa: F401 - register the task
        import numpy as np
        from isaacsim.core.utils.stage import create_new_stage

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
