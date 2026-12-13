"""Train, shortlist and evaluate G1 zero-entropy gain-adaptation checkpoints."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import traceback
from importlib.metadata import version
from pathlib import Path
from statistics import median, quantiles

from g1_baseline import TASK, configure_forward_command, evaluate_speed, make_env
from gain_run import (
    ROOT, launch, new_directory, positive_float, positive_int, restore_configs, save_configs, save_json,
)

SPEEDS = (0.5, 1.0)


def nonnegative_weight(text):
    weight = float(text)
    if not math.isfinite(weight) or weight < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative reward weight")
    return weight


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train")
    train.add_argument("--resume", type=Path, help="G1 gain or fixed-PD checkpoint alongside its params directory.")
    scope = train.add_mutually_exclusive_group()
    scope.add_argument("--fixed-pd", action="store_true", help="Use the legacy fixed-PD observation layout.")
    scope.add_argument("--gain-scope", choices=("fixed", "lower", "full"),
                       help="Start a matched comparison run with full gain observations.")
    train.add_argument("--max_iterations", type=positive_int,
                       help="Total PPO updates including those completed in the checkpoint.")
    train.add_argument("--alternation-weight", type=nonnegative_weight,
                       help="Bonus per confirmed support switch (lower-body default 0.02, 0 disables).")
    train.add_argument("--gait", choices=("progression", "phase"),
                       help="Fresh gait experiment with foot progression or phase-based shaping.")
    train.add_argument("--foot-progression-weight", type=nonnegative_weight,
                       help="Phase experiment landing bonus (default 0; use 0.06 for the control).")
    command = train.add_mutually_exclusive_group()
    command.add_argument("--tracking-speed", type=positive_float,
                       help="Fix the forward velocity command in m/s.")
    command.add_argument("--joint-motion", action="store_true", help="Train standing, straight motion and turns together.")
    train.add_argument("--gait-refinement", action="store_true",
                       help="Enable experiment 10 for a fresh joint-motion run.")
    train.add_argument("--gait-refinement-config", type=Path, help="JSON overrides for experiment 10 rewards.")
    train.add_argument("--command-normalization", choices=("fixed", "dynamic"))
    train.add_argument("--phase-period", choices=("adaptive", "fixed"))
    train.add_argument("--turn-period", nargs=2, type=positive_float, metavar=("LOW_YAW_S", "HIGH_YAW_S"))
    train.add_argument("--early-stop", choices=("shadow", "enforce", "off"))
    train.add_argument("--monitor-config", type=Path, help="JSON overrides for the performance monitoring thresholds.")
    train.add_argument("--skip-final-eval", action="store_true", help="Skip automatic screening and ranking for this run.")
    train.add_argument("--preflight", action="store_true",
                       help="Check the command and one simulation step without updating PPO.")
    train.add_argument("--num_envs", type=positive_int)
    train.add_argument("--seed", type=int)
    shortlist = modes.add_parser("candidates")
    shortlist.add_argument("--run_dir", type=Path, required=True)
    backtest = modes.add_parser("backtest", help="Replay early-stop rules against comparable completed runs.")
    backtest.add_argument("--run-dir", type=Path, nargs="+", required=True)
    backtest.add_argument("--monitor-config", type=Path)
    backtest.add_argument("--output", type=Path)
    review = modes.add_parser("evaluate")
    review.add_argument("--checkpoint", nargs="+", type=Path, required=True)
    review.add_argument("--speeds", nargs="+", type=positive_float, default=SPEEDS,
                        help="Forward commands in m/s (default: 0.5 1.0).")
    review.add_argument("--max-rmse", nargs="+", type=positive_float, metavar="LIMIT",
                        help="Per-speed acceptance thresholds in m/s, set before evaluation.")
    review.add_argument("--num_envs", type=positive_int, default=32)
    review.add_argument("--seed", type=int, default=42)
    for mode in (train, review):
        mode.add_argument("--device", default="cuda:0")
        mode.add_argument("--output_dir", type=Path)
        mode.set_defaults(headless=True)
    args = parser.parse_args()
    if args.mode == "evaluate":
        if len(set(args.speeds)) != len(args.speeds):
            parser.error("--speeds must be distinct")
        if args.max_rmse is not None and len(args.max_rmse) != len(args.speeds):
            parser.error("--max-rmse requires one limit per requested speed")
    if args.mode != "train":
        return args
    if args.gait_refinement_config and not args.gait_refinement:
        parser.error("--gait-refinement-config requires --gait-refinement")
    if args.gait_refinement:
        if not args.joint_motion:
            parser.error("--gait-refinement requires --joint-motion")
        if (args.foot_progression_weight not in (None, 0.0) or args.phase_period == "fixed"
                or args.command_normalization == "dynamic"
                or (args.turn_period and tuple(args.turn_period) != (1.2, 0.8))):
            parser.error("--gait-refinement requires the experiment 09 command and phase settings")
    if args.max_iterations is None and not args.resume:
        args.max_iterations = 1000 if args.gait_refinement else 3000
    if args.joint_motion and (args.resume or args.gait or args.fixed_pd or args.gain_scope or args.alternation_weight is not None):
        parser.error("--joint-motion starts a fresh lower-limb gain policy with phase rewards")
    if not args.joint_motion and any((args.command_normalization, args.phase_period, args.turn_period)):
        parser.error("Command normalization and phase options require a fresh --joint-motion run")
    if not (args.joint_motion or args.resume) and any((args.early_stop, args.monitor_config, args.skip_final_eval)):
        parser.error("Training monitoring options require --joint-motion or a saved joint-motion checkpoint")
    if args.gait is None and not args.joint_motion:
        if args.resume is None and not args.fixed_pd and args.gain_scope is None and args.alternation_weight is None:
            args.gait = "phase"
    if args.foot_progression_weight is not None and args.gait != "phase" and not args.joint_motion:
        parser.error("--foot-progression-weight requires --gait phase")
    if args.mode == "train" and args.gait is not None:
        if args.resume is not None or args.fixed_pd or args.gain_scope is not None:
            parser.error("--gait starts fresh with capped lower-limb gains")
        if args.alternation_weight not in (None, 0.0):
            parser.error("--gait disables the legacy support-switch bonus")
    return args


def train(args):
    from g1_gain.env import (
        G1GainFlatEnvCfg, configure_alternation, configure_gait, configure_gait_refinement, configure_joint_motion,
    )
    from g1_gain.gait import REFINEMENT_TARGETS
    from g1_gain.learning import G1TrainingRunner, PerformanceStop, configure_policy_mean_limits, runner_config
    from g1_gain.monitor import ReviewRules
    from g1_gain.motion import COMMAND_CLASSES, COMMAND_CYCLE
    from g1_motion_batch import write_json

    if args.resume:
        if args.gain_scope is not None:
            raise ValueError("Run --resume without --gain-scope to use the saved action and observation layout.")
        args.resume = args.resume.expanduser().resolve(strict=True)
        cfg, agent = restore_configs(args.resume)
        configure_policy_mean_limits(agent)
        if type(cfg) is not G1GainFlatEnvCfg:
            raise ValueError("Resume requires a checkpoint from g1_gain.sh.")
        action_cfg = cfg.actions.joint_gain
        action_cfg.learn_gains = getattr(action_cfg, "learn_gains", True)
        action_cfg.full_gain_scope = getattr(action_cfg, "full_gain_scope", False)
        action_cfg.full_gain_observation = getattr(action_cfg, "full_gain_observation", False)
        if args.fixed_pd and action_cfg.learn_gains:
            raise ValueError("Cannot resume a variable-gain checkpoint as fixed PD.")
    else:
        cfg = G1GainFlatEnvCfg()
        cfg.scene.num_envs, cfg.seed = 2048, 42
        action_cfg = cfg.actions.joint_gain
        action_cfg.learn_gains = not (args.fixed_pd or args.gain_scope == "fixed")
        action_cfg.full_gain_scope = args.gain_scope == "full"
        action_cfg.full_gain_observation = args.gain_scope is not None
        agent = runner_config(action_cfg)

    if args.gait is not None:
        configure_gait(cfg, args.gait, args.foot_progression_weight)
    if args.joint_motion:
        normalization = args.command_normalization or "fixed"
        configure_joint_motion(cfg, args.phase_period or "adaptive", normalization,
                               args.foot_progression_weight, args.turn_period or (1.2, 0.8))
        agent["policy"]["command_normalization"] = normalization
    if args.gait_refinement:
        configure_gait_refinement(cfg, refinement_options(args.gait_refinement_config))
    refinement = getattr(cfg, "gait_refinement", None)
    if args.max_iterations is None:
        args.max_iterations = 1000 if refinement else 3000
    motion = getattr(cfg, "joint_motion", None)
    if motion and (args.tracking_speed is not None or args.alternation_weight is not None):
        raise ValueError("The saved joint-motion task owns its command distribution and gait rewards")
    if not motion and (args.early_stop or args.monitor_config or args.skip_final_eval):
        raise ValueError("The checkpoint does not contain the joint-motion task")
    weight = configure_alternation(cfg, 0.0 if args.gait is not None or motion else args.alternation_weight)
    if args.tracking_speed is not None:
        configure_forward_command(cfg, args.tracking_speed)
    args.num_envs = cfg.scene.num_envs if args.num_envs is None else args.num_envs
    args.seed = cfg.seed if args.seed is None else args.seed
    cfg.scene.num_envs, cfg.seed, cfg.sim.device = args.num_envs, args.seed, args.device
    scope = ("full" if action_cfg.full_gain_scope else "lower") if action_cfg.learn_gains else "fixed"
    action_dim = agent["policy"]["position_dim"] + agent["policy"]["gain_dim"]
    default_parent = ROOT / "runs" / ("g1_joint_motion" if motion else "g1_gain" if action_cfg.learn_gains else "g1_fixed_pd_control")
    if refinement:
        default_parent = ROOT / "runs" / "10-g1-gait-refinement"
    directory = new_directory(args.output_dir, default_parent)
    cfg.log_dir = str(directory)
    save_configs(directory, cfg, agent)
    progression = getattr(cfg.rewards, "foot_progression", None)
    clearance = getattr(cfg.rewards, "swing_clearance_error", None)
    phase = getattr(cfg.rewards, "phase_contact_match", None)
    metadata = {
        "forward_command_range_m_s": cfg.commands.base_velocity.ranges.lin_vel_x,
        "task": TASK, "control_mode": "fixed_pd" if scope == "fixed" else "variable_gain",
        "gait": getattr(cfg, "gait", None), "alternation_weight": weight,
        "foot_progression_weight": progression.weight if progression is not None else None,
        "swing_clearance_target_m": clearance.params.get("target_height", 0.05) if clearance is not None and not refinement else None,
        "phase_contact_reduction": (
            "sum" if phase.params.get("sum_feet", False) else "mean"
        ) if phase is not None else None,
        "kp_step": action_cfg.kp_step, "kd_step": action_cfg.kd_step,
        "gain_scope": scope, "full_gain_observation": action_cfg.full_gain_observation,
        "seed": args.seed, "num_envs": args.num_envs,
        "max_iterations": args.max_iterations, "entropy_coef": agent["algorithm"]["entropy_coef"],
        "resume": str(args.resume) if args.resume else None,
        "versions": {package: version(package) for package in ("isaaclab", "isaacsim", "rsl-rl-lib", "torch")},
    }
    if motion:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
        metadata.update({"git_commit": commit.stdout.strip() or None, "joint_motion": motion,
                         "action_dim": action_dim, "action_scales_and_limits": {
                             key: getattr(action_cfg, key) for key in ("position_scale", "gain_scale", "gain_ratio_range", "kp_step", "kd_step")
                         } | {key: agent["policy"][key] for key in ("position_mean_limit", "gain_mean_limit")},
                         "command_sampling": dict(zip(COMMAND_CLASSES, (COMMAND_CYCLE.count(i) / len(COMMAND_CYCLE)
                                                                        for i in range(len(COMMAND_CLASSES))))),
                         "arc_yaw_limit": "1 - 0.3 * vx", "command_resample_s": (3.0, 6.0),
                         "phase_contact_weight": phase.weight, "standing_quality_weight": cfg.rewards.standing_quality.weight})
    if refinement:
        metadata["gait_refinement"] = {
            **refinement,
            "targets": {
                "columns": ["speed_m_s", "step_length_m", "landing_interval_s", "ankle_min_m", "ankle_max_m"],
                "rows": REFINEMENT_TARGETS,
            },
            "clearance_weight": clearance.weight,
            "turn_clearance_target_m": 0.08,
            "event_normalization": "divide by control dt; early landings cannot earn length reward",
        }
    save_json(directory / "run.json", metadata)
    print(f"G1 {scope} gain scope, {action_dim} actions, output: {directory}", flush=True)
    env = make_env(args, cfg, agent)
    try:
        runner = G1TrainingRunner(env, agent, log_dir=str(directory), device=args.device)
        runner.add_git_repo_to_log(__file__)
        restored = {}
        if args.resume:
            restored = runner.load(str(args.resume), load_optimizer=True, map_location=args.device) or {}
            runner.current_learning_iteration += 1
        if motion:
            overrides = json.loads(args.monitor_config.read_text(encoding="utf-8")) if args.monitor_config else {}
            rules = ReviewRules(**(restored.get("motion_monitor_config", {}) | overrides))
            mode = args.early_stop or restored.get("motion_review_mode", "enforce" if refinement else "shadow")
            runner.configure_monitor(rules, mode, ROOT / "script" / "evaluate_g1_motion.py", restored.get("motion_monitor"))
            if args.resume:
                runner.inherit_backups(args.resume)
            runner.motion_save_interval = runner.save_interval
            runner.save_interval = args.max_iterations + 1  # Upstream still saves iteration zero and the final model.
            metadata.update({"monitor": runner.motion_monitor.config(), "early_stop": mode,
                             "automatic_evaluation": not args.skip_final_eval})
            write_json(directory / "run.json", metadata)
        if args.preflight:
            import torch

            with torch.inference_mode():
                actions = runner.get_inference_policy()(env.get_observations())
                obs, rewards, _, _ = env.step(actions)
                if not all(torch.isfinite(value).all().item() for value in (actions, rewards, *obs.values())):
                    raise RuntimeError("G1 preflight produced non-finite output")
                if args.tracking_speed is not None:
                    command = env.unwrapped.command_manager.get_command("base_velocity")
                    expected = command.new_tensor([args.tracking_speed, 0.0, 0.0]).expand_as(command)
                    torch.testing.assert_close(command, expected)
                if motion:
                    verify_command_features(runner.alg.policy, obs)
                    term = env.unwrapped.command_manager.get_term("base_velocity")
                    for _ in range(2):
                        before = term.switches.clone()
                        term.time_left.zero_()
                        actions = runner.get_inference_policy()(obs)
                        obs, rewards, _, _ = env.step(actions)
                        runner.alg.require_finite("preflight outputs", (actions, rewards, *obs.values()))
                        if not (term.switches > before).any():
                            raise RuntimeError("No command switch was observed in joint-motion preflight")
                        for group, slot in runner.alg.policy.command_slices.items():
                            observed = obs[group][:, -1, slot] if group == "history" else obs[group][:, slot]
                            torch.testing.assert_close(observed, term.command)
                    print(f"Joint-motion preflight verified two command switches and command slot layouts: "
                          f"{runner.alg.policy.command_slices}", flush=True)
            print(f"G1 preflight passed: {args.num_envs} environments, forward range "
                  f"{cfg.commands.base_velocity.ranges.lin_vel_x} m/s", flush=True)
            return
        first = runner.current_learning_iteration
        remaining = args.max_iterations - first
        if remaining < 1:
            raise ValueError("Checkpoint already reached the requested total updates.")
        print(f"[G1] Starting iterations {first}–{args.max_iterations - 1} "
              f"({remaining} PPO updates)", flush=True)
        if not motion:
            return runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=True)
        status = {"status": "running", "last_valid_iteration": first - 1}
        write_json(directory / "training_status.json", status)
        try:
            runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=True)
            status = {"status": "completed"}
        except PerformanceStop as stop:
            runner.save(str(directory / f"model_{runner.last_valid_iteration}.pt"))
            status = {"status": "early_stopped", "reason": str(stop)}
        except BaseException as error:
            status = {"status": "failed", "reason": f"{type(error).__name__}: {error}",
                      "failed_iteration": runner.last_valid_iteration + 1}
            raise
        finally:
            status.update(last_valid_iteration=runner.last_valid_iteration,
                          completed_updates=runner.last_valid_iteration + 1,
                          latest_checkpoint=str(directory / "latest.pt") if (directory / "latest.pt").is_file()
                          else str(args.resume) if args.resume else None)
            write_json(directory / "training_status.json", status)
        if not args.skip_final_eval:
            return directory
    finally:
        env.close()


def refinement_options(path):
    from g1_gain.gait import REFINEMENT_DEFAULTS

    overrides = json.loads(path.read_text(encoding="utf-8")) if path else {}
    if not isinstance(overrides, dict) or overrides.keys() - REFINEMENT_DEFAULTS.keys():
        raise ValueError("Expected a JSON object containing only experiment 10 reward options")
    options = REFINEMENT_DEFAULTS | overrides
    for name, value in options.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    for name in ("length_sigma_m", "min_air_s", "confirm_contact_s", "restart_ramp_s", "history_timeout_s"):
        if not options[name] > 0:
            raise ValueError(f"{name} must be positive")
    for name in ("interval_tolerance", "arc_interval_relaxation", "arc_length_reduction"):
        if not options[name] < 1:
            raise ValueError(f"{name} must be below one")
    if options["gate_start_m_s"] >= options["gate_full_m_s"]:
        raise ValueError("Movement gate must reach full strength above its start speed")
    return options


def verify_command_features(policy, obs):
    import torch

    for group, slot in policy.command_slices.items():
        frame = obs[group][:1].clone()
        for vx, yaw in ((0.0, 0.0), (0.5, -0.5), (1.0, 0.5), (2.0, 1.0)):
            frame[..., slot] = frame.new_tensor((vx, 0.0, yaw))
            transformed = policy.transform_observations(frame, group)[..., slot]
            if policy.command_normalization == "fixed":
                expected = frame.new_tensor((vx / 2, 0.0, yaw)).expand_as(transformed)
                torch.testing.assert_close(transformed, expected)


def iteration(path):
    match = re.fullmatch(r"model_(\d+)\.pt", path.name)
    if not match:
        raise ValueError(f"Expected a checkpoint named model_<iteration>.pt: {path}")
    return int(match[1])


def shortlist(args):
    from g1_gain.evaluation import first_sustained_drop
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    run = args.run_dir.expanduser().resolve(strict=True)
    event = EventAccumulator(str(run), size_guidance={"scalars": 0}).Reload()
    tag = "Train/mean_reward_without_alternation"
    if tag not in event.Tags()["scalars"]:
        tag = "Train/mean_reward"
    reward = {item.step: item.value for item in event.Scalars(tag)}
    contact = {item.step: item.value for item in event.Scalars("Episode_Termination/base_contact")}
    window, span = 50, 100
    smoothed = {}
    for step in sorted(reward):
        values = [reward.get(i, float("nan")) for i in range(step - window + 1, step + 1)]
        if all(math.isfinite(value) for value in values):
            smoothed[step] = median(values)
    if len(smoothed) < span:
        raise ValueError("Not enough complete reward history to find a plateau.")
    baseline = next(iter(smoothed.values()))
    top_reward = quantiles(smoothed.values(), n=10, method="inclusive")[-1]
    # A resumed policy can start on the plateau and decline without first improving.
    metadata = run / "run.json"
    resumed = metadata.is_file() and json.loads(metadata.read_text(encoding="utf-8")).get("resume")
    if resumed:
        cutoff = top_reward - 0.10 * abs(top_reward)
    elif top_reward > baseline:
        cutoff = baseline + 0.90 * (top_reward - baseline)
    else:
        print("No sustained reward improvement over the first complete window.")
        return
    checkpoints = sorted(run.glob("model_*.pt"), key=iteration)
    streak = 0
    starts = set()
    for step, reward_median in smoothed.items():
        streak = streak + 1 if reward_median >= cutoff and step - 1 in smoothed else int(reward_median >= cutoff)
        if streak >= span:
            starts.add(step - span + 1)
    for start in sorted(starts):
        early = [path for path in checkpoints if start <= iteration(path) <= start + span]
        rates = [contact.get(i, float("nan")) for i in range(start, start + span)]
        if len(early) < 2 or not all(math.isfinite(rate) for rate in rates):
            continue
        mid = span // 2
        first, second = median(rates[:mid]), median(rates[mid:])
        if second > first + 0.05:
            continue
        print(f"Plateau {start}–{start + span - 1}, median reward cutoff {cutoff:.3f}, "
              f"torso contact {first:.1%} → {second:.1%}")
        drop = first_sustained_drop(smoothed, start + span, cutoff, window)
        print(f"First sustained drop ({window} iterations below cutoff): {drop if drop is not None else 'none'}")
        for path in early[:3]:
            print(path)
        return
    print("No qualifying plateau with saved checkpoints and stable torso contact.")


def evaluate(args, app):
    from g1_gain.env import G1GainFlatEnvCfg
    from g1_gain.evaluation import sample_gain_replay
    from go2_gain.learning import GainRunner
    from isaacsim.core.utils.stage import create_new_stage

    checkpoints = sorted({p.expanduser().resolve(strict=True) for p in args.checkpoint}, key=iteration)
    directory = new_directory(args.output_dir, checkpoints[0].parent / "evaluation")
    print(f"Evaluation output: {directory}", flush=True)
    summary = []
    for i, checkpoint in enumerate(checkpoints):
        args.checkpoint = checkpoint
        cfg, _ = restore_configs(checkpoint)
        if type(cfg) is not G1GainFlatEnvCfg:
            raise ValueError(f"Expected a checkpoint from g1_gain.sh: {checkpoint}")
        results = []
        for speed in args.speeds:
            if i or results:
                create_new_stage()
            trace = directory / f"{i + 1}_{checkpoint.stem}_{speed}_mps.csv"
            results.append(evaluate_speed(args, speed, app, runner_type=GainRunner,
                                          trace_path=trace, sample_func=sample_gain_replay))
        candidate = {"checkpoint": str(checkpoint), "results": results}
        if args.max_rmse is not None:
            candidate["passed"] = all(
                result["completed"] == args.num_envs and result["vx_rmse_m_s"] <= limit
                for result, limit in zip(results, args.max_rmse, strict=True)
            )
        summary.append(candidate)
        print(candidate, flush=True)
        save_json(directory / "summary.json", {
            "num_envs": args.num_envs, "seed": args.seed, "duration_s": 20.0,
            "speeds_m_s": args.speeds, "max_rmse_m_s": args.max_rmse, "candidates": summary,
        })
    if args.max_rmse is not None:
        first = next((item["checkpoint"] for item in summary if item["passed"]), None)
        print(f"Earliest passing checkpoint: {first or 'none'}", flush=True)


def main():
    args = parse_args()
    if args.mode == "candidates":
        shortlist(args)
        return
    if args.mode == "backtest":
        from dataclasses import asdict
        from g1_gain.monitor import ReviewRules
        from g1_motion_batch import backtest, write_json

        rules = ReviewRules(**(json.loads(args.monitor_config.read_text(encoding="utf-8")) if args.monitor_config else {}))
        runs = [backtest(path.resolve(strict=True), rules) for path in args.run_dir]
        scored = [run for run in runs if run["status"] == "scored"]
        count = sum(run["screening_excellent_models"] for run in scored)
        seconds = sum(run["training_time_s"] for run in scored)
        result = {"rules": asdict(rules), "runs": runs, "scored_runs": len(scored),
                  "excellent_models_lost_rate": sum(run["excellent_models_lost"] for run in scored) / count if count else None,
                  "best_preserved_rate": sum(run["best_preserved"] for run in scored) / len(scored) if scored else None,
                  "net_time_saved_rate": sum(run["net_time_saved_s"] for run in scored) / seconds if seconds else None}
        if args.output:
            write_json(args.output, result)
        else:
            print(json.dumps(result, indent=2, allow_nan=False))
        return
    launcher = launch(args)
    evaluation_run = None
    try:
        import isaaclab_tasks  # noqa: F401 -- registers the official G1 task

        if args.mode == "train":
            evaluation_run = train(args)
        else:
            evaluate(args, launcher.app)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        sys.exit(1)
    if evaluation_run:
        handoff = os.environ.get("G1_MOTION_EVAL_HANDOFF")
        if handoff:
            Path(handoff).write_text(f"{evaluation_run}\n{args.device}\n", encoding="utf-8")
        else:
            print(f"Batch evaluation: bash script/evaluate_g1_motion.sh --run-dir {str(evaluation_run)!r}", flush=True)
    launcher.app.close()


if __name__ == "__main__":
    main()
