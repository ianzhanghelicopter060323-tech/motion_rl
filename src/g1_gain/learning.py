"""G1 training uses the shared dual-actor PPO implementation."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import mean

import torch

from go2_gain.learning import GainRunner, runner_config as shared_config

from .monitor import MotionMonitor, confirm_review
from .motion import COMMAND_CLASSES


def configure_policy_mean_limits(agent):
    # Keep Gaussian means within a range that covers the default G1 joint
    # targets and lower-limb gains at their configured action scales.
    agent["policy"].setdefault("position_mean_limit", 16.0)
    agent["policy"].setdefault("gain_mean_limit", 256.0)


def runner_config(action_cfg):
    agent = shared_config()
    gain_dim = 74 if action_cfg.full_gain_scope else 24
    agent["policy"].update(position_dim=37, gain_dim=gain_dim if action_cfg.learn_gains else 0)
    configure_policy_mean_limits(agent)
    return agent


class G1TrainingRunner(GainRunner):
    motion_monitor = None

    def configure_monitor(self, rules, mode, review_script, saved_state=None):
        self.motion_monitor = MotionMonitor(rules, saved_state)
        self.review_mode = mode
        self.review_script = review_script
        self.last_valid_iteration = self.current_learning_iteration - 1
        self.switch_count = 0

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        super().log(locs, width=width, pad=pad)
        step, total = locs["it"], locs["tot_iter"]
        if locs["rewbuffer"]:
            task = self.env.unwrapped
            weight = task.cfg.rewards.feet_alternation.weight
            support = task.action_manager.get_term("joint_gain").support
            count = len(locs["rewbuffer"])
            bonus = weight * support.completed_bonus[-count:].mean().item()
            self.writer.add_scalar("Train/mean_reward_without_alternation", mean(locs["rewbuffer"]) - bonus, step)
        print(f"[G1] Iteration {step}/{total - 1} | updates completed {step + 1}/{total}", flush=True)
        if self.motion_monitor is not None:
            self.last_valid_iteration = step
            self.log_joint_motion(locs)

    @torch.inference_mode()
    def log_joint_motion(self, locs):
        task = self.env.unwrapped
        step = locs["it"]
        totals = task.g1_motion_totals.tolist()
        task.g1_motion_totals.zero_()
        term = task.command_manager.get_term("base_velocity")
        switches = int(term.switches.sum())
        observations = locs["obs"]["policy"]
        policy = self.alg.policy
        slot = policy.command_slices["policy"]
        raw = observations[:, slot]
        before = policy.transform_observations(observations, "policy", clip=False)[:, slot]
        after = before.clamp(-10, 10)
        row = {"updates": step + 1, "totals": totals, "switches": switches - self.switch_count,
               "contacts": sum(t[3] for t in totals), "episodes": sum(t[4] for t in totals),
               "reward": mean(locs["rewbuffer"]) if locs["rewbuffer"] else None,
               "length_fraction": mean(locs["lenbuffer"]) / self.env.max_episode_length if locs["lenbuffer"] else None,
               "iteration_time_s": locs["collection_time"] + locs["learn_time"], "ppo": locs["loss_dict"],
               "command_sample": {"raw": raw[0].tolist(), "before_clip": before[0].tolist(), "after_clip": after[0].tolist(),
                                  "std": raw.std(dim=0, unbiased=False).tolist(),
                                  "normalizer_std": policy.frame_norm.std[slot].tolist(),
                                  "clip_fraction": ((before < -10) | (before > 10)).float().mean(dim=0).tolist()}}
        self.switch_count = switches
        for name, (count, vx, yaw, _, _) in zip(COMMAND_CLASSES, totals, strict=True):
            self.writer.add_scalar(f"Motion/{name}/samples", count, step)
            if count:
                self.writer.add_scalar(f"Motion/{name}/vx_rmse", (vx / count) ** 0.5, step)
                self.writer.add_scalar(f"Motion/{name}/yaw_rmse", (yaw / count) ** 0.5, step)
        refinement = getattr(task, "g1_refinement", None)
        if refinement is not None:
            fields = ("alternating_landings", "length_scored_landings", "frequency_reward",
                      "length_reward", "clearance_reward")
            row["gait_refinement"] = dict(zip(fields, refinement.totals.tolist(), strict=True))
            refinement.totals.zero_()
            for name, value in row["gait_refinement"].items():
                self.writer.add_scalar(f"GaitRefinement/{name}", value, step)
        self.append_record("motion_metrics.jsonl", row)
        trigger, backups = self.motion_monitor.update(row)
        if backups:
            self.save_aliases(backups)
        if (step + 1) % self.motion_save_interval == 0:
            self.save(str(Path(self.log_dir) / f"model_{step}.pt"))
        if trigger and self.review_mode != "off":
            if self.review(trigger, row):
                raise PerformanceStop(trigger)

    def append_record(self, name, row):
        with (Path(self.log_dir) / name).open("a", encoding="utf-8") as output:
            output.write(json.dumps(row, allow_nan=False) + "\n")

    def review(self, trigger, row):
        root = Path(self.log_dir)
        directory = root / "reviews" / str(row["updates"])
        directory.mkdir(parents=True)
        checkpoint = root / f"review_{row['updates']}.pt"
        self.save_snapshot(checkpoint)
        command = [sys.executable, str(self.review_script), "--checkpoint", str(checkpoint),
                   "--output_dir", str(directory / "results"), "--device", self.device]
        for name in ("steady_0", "steady_0.5", "steady_1", "steady_2", "turn_left", "turn_right", "arc_left", "arc_right"):
            command.extend(("--scenario", name))
        started = time.monotonic()
        record = {"trigger": trigger, "updates": row["updates"], "mode": self.review_mode,
                  "evidence": self.motion_monitor.state["checks"][-1], "confirmed": None}
        try:
            with (directory / "simulator.log").open("w", encoding="utf-8") as output:
                subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True, timeout=1800)
            summary = json.loads((directory / "results" / "summary.json").read_text(encoding="utf-8"))
            record["confirmed"] = confirm_review(summary, 32, self.motion_monitor.rules.max_tracking_error, trigger)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            record["error"] = str(error)
        record["review_time_s"] = time.monotonic() - started
        self.append_record("reviews.jsonl", record)
        return self.review_mode == "enforce" and record["confirmed"] is True

    def save_snapshot(self, path, infos=None):
        metadata = dict(infos or {}, motion_monitor=self.motion_monitor.state,
                        motion_monitor_config=self.motion_monitor.config(), motion_review_mode=self.review_mode,
                        updates=self.current_learning_iteration + 1)
        atomic_checkpoint(path, {"model_state_dict": self.alg.policy.state_dict(),
                                 "optimizer_state_dict": self.alg.optimizer.state_dict(),
                                 "iter": self.current_learning_iteration, "infos": metadata})

    def save_aliases(self, names):
        root = Path(self.log_dir)
        first, *remaining = names
        self.save_snapshot(root / first)
        for name in remaining:
            atomic_link(root / first, root / name)

    def inherit_backups(self, checkpoint):
        root = Path(self.log_dir)
        state = self.motion_monitor.state
        for key in ("best_train", "best_tracking"):
            if state.get(key) is None:
                continue
            source = checkpoint.parent / f"{key}.pt"
            expected = state.get(f"{key}_updates")
            if source.is_file() and expected is not None:
                saved = torch.load(source, map_location="cpu", weights_only=True)
                if saved["iter"] + 1 == expected:
                    # Copy across filesystems while leaving the parent run intact.
                    target = root / source.name
                    temp = target.with_suffix(".pt.tmp")
                    shutil.copyfile(source, temp)
                    os.replace(temp, target)
                    continue
            state[key] = None
            state.pop(f"{key}_updates", None)

    def save(self, path, infos=None):
        if self.motion_monitor is None:
            return super().save(path, infos)
        self.save_snapshot(Path(path), infos)
        atomic_link(Path(path), Path(self.log_dir) / "latest.pt")


class PerformanceStop(Exception):
    """A separate deterministic simulation confirmed the configured stop condition."""


def atomic_checkpoint(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            torch.save(payload, output)
            output.flush()
            os.fsync(output.fileno())
            output.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def atomic_link(source, target):
    temporary = target.with_suffix(".pt.tmp")
    temporary.unlink(missing_ok=True)
    os.link(source, temporary)
    os.replace(temporary, target)
