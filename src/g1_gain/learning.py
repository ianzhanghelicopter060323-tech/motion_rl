"""G1 training uses the shared dual-actor PPO implementation."""

from statistics import mean

from go2_gain.learning import GainRunner, runner_config as shared_config


def configure_policy_mean_limits(agent):
    # Keep Gaussian means within a range that covers the default G1 joint
    # targets and lower-limb gains at their configured action scales.
    agent["policy"].setdefault("position_mean_limit", 16.0)
    agent["policy"].setdefault("gain_mean_limit", 256.0)


def configure_g1_training_numerics(agent):
    configure_policy_mean_limits(agent)
    policy = agent["policy"]
    if (policy.get("position_dim"), policy.get("gain_dim")) == (37, 74):
        agent["algorithm"]["match_rollout_batch"] = True


def runner_config(action_cfg):
    agent = shared_config()
    gain_dim = 74 if action_cfg.full_gain_scope else 24
    agent["policy"].update(position_dim=37, gain_dim=gain_dim if action_cfg.learn_gains else 0)
    configure_g1_training_numerics(agent)
    return agent


class G1TrainingRunner(GainRunner):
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
