"""Single-device GainAdaptor training for rsl-rl-lib 3.0.1."""

import json
import sys

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F
from rsl_rl.algorithms import PPO
from rsl_rl.networks import EmpiricalNormalization, MLP
from rsl_rl.runners import OnPolicyRunner

NORMALIZED_OBS_LIMIT = 10.0


def runner_config():
    """Return fresh settings suitable for JSON logging alongside the checkpoint."""
    return {
        "num_steps_per_env": 24,
        "save_interval": 50,
        "logger": "tensorboard",
        "obs_groups": {"policy": ["policy", "history"], "critic": ["critic"]},
        "policy": {
            "actor_hidden_dims": [512, 256, 128],
            "critic_hidden_dims": [512, 256, 128],
            "estimator_hidden_dims": [256, 128],
            "latent_dim": 16,
            "position_std": 1.0,
            "gain_std": 0.25,
        },
        "algorithm": {
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 0.001,
            "schedule": "fixed",
            "desired_kl": None,
            "clip_param": 0.2,
            "gamma": 0.99,
            "lam": 0.95,
            "value_loss_coef": 1.0,
            "entropy_coef": 0.0,
            "use_clipped_value_loss": True,
            "max_grad_norm": 1.0,
            "auxiliary_coef": 1.0,
            "latent_beta": 0.01,
        },
    }


class DualActorCritic(nn.Module):
    is_recurrent = False

    def __init__(self, obs, actor_hidden_dims, critic_hidden_dims, estimator_hidden_dims,
                 latent_dim, position_std, gain_std, position_dim=12, gain_dim=24,
                 position_mean_limit=None, gain_mean_limit=None, command_normalization=None,
                 command_slices=None):
        super().__init__()
        history_len, frame_dim = obs["history"].shape[1:]
        if obs["policy"].shape[1:] != (frame_dim,) or obs["velocity_target"].shape[1:] != (3,):
            raise ValueError("Expected policy frames [N,D], history [N,H,D] and body velocity [N,3]")
        critic_dim = obs["critic"].shape[1]
        self.frame_norm = EmpiricalNormalization(frame_dim)
        self.critic_norm = EmpiricalNormalization(critic_dim)
        self.latent_dim = latent_dim
        self.command_normalization = command_normalization
        self.command_slices = command_slices or {}
        self.estimator = MLP(history_len * frame_dim, 3 + 2 * latent_dim, estimator_hidden_dims)
        actor_dim = frame_dim + 3 + latent_dim
        self.position_dim = position_dim
        self.gain_dim = gain_dim
        self.position_mean_limit = position_mean_limit
        self.gain_mean_limit = gain_mean_limit
        self.position_actor = MLP(actor_dim, position_dim, actor_hidden_dims)
        self.gain_actor = MLP(actor_dim, gain_dim, actor_hidden_dims) if gain_dim else None
        if self.gain_actor is not None:
            nn.init.zeros_(self.gain_actor[-1].weight)
            nn.init.zeros_(self.gain_actor[-1].bias)
        self.critic = MLP(critic_dim, 1, critic_hidden_dims)
        std = torch.tensor([position_std] * position_dim + [gain_std] * gain_dim)
        self.log_std = nn.Parameter(std.log())
        self.distribution = None

    def policy_outputs(self, obs):
        history = self.normalize_frames(obs["history"], "history").flatten(1)
        estimated = self.estimator(history)
        velocity, mean, log_variance = estimated.split((3, self.latent_dim, self.latent_dim), dim=-1)
        features = torch.cat((self.normalize_frames(obs["policy"]), velocity, mean), dim=-1)
        action_mean = self.position_actor(features)
        if self.position_mean_limit is not None:
            action_mean = self.bound_mean(action_mean, self.position_mean_limit)
        if self.gain_actor is not None:
            gain_mean = self.gain_actor(features)
            if self.gain_mean_limit is not None:
                gain_mean = self.bound_mean(gain_mean, self.gain_mean_limit)
            action_mean = torch.cat((action_mean, gain_mean), dim=-1)
        return action_mean, velocity, mean, log_variance

    @staticmethod
    def bound_mean(mean, limit):
        # Keep nonfinite outputs visible to the PPO consistency diagnostics.
        return torch.where(mean.isfinite(), mean.clamp(-limit, limit), mean)

    def transform_observations(self, frames, group, clip=True):
        normalizer = self.critic_norm if group == "critic" else self.frame_norm
        normalized = normalizer(frames)
        if self.command_normalization == "fixed":
            slot = self.command_slices[group]
            normalized[..., slot] = frames[..., slot] / frames.new_tensor((2.0, 1.0, 1.0))
        return normalized.clamp(-NORMALIZED_OBS_LIMIT, NORMALIZED_OBS_LIMIT) if clip else normalized

    def normalize_frames(self, frames, group="policy"):
        return self.transform_observations(frames, group)

    def update_distribution(self, action_mean):
        self.distribution = Normal(action_mean, self.log_std.exp(), validate_args=False)

    def act(self, obs, **kwargs):
        self.update_distribution(self.policy_outputs(obs)[0])
        return self.distribution.sample()

    def act_inference(self, obs):
        return self.policy_outputs(obs)[0]

    def evaluate(self, obs, **kwargs):
        critic = self.transform_observations(obs["critic"], "critic")
        return self.critic(critic)

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(-1)

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(-1)

    def reset(self, dones=None):
        # History and episode boundaries are managed by the environment.
        pass

    def update_normalization(self, obs):
        # The runner calls this during collection. Freeze statistics until PPO
        # finishes, so the first recomputed action ratio uses identical inputs.
        pass

    @torch.no_grad()
    def finish_rollout(self, obs):
        self.frame_norm.update(obs["policy"].flatten(0, 1))
        self.critic_norm.update(obs["critic"].flatten(0, 1))


class GainPPO(PPO):
    """Use upstream GAE and rollout storage, adding Eq. 7 to each PPO minibatch."""

    def __init__(self, policy, auxiliary_coef, latent_beta, **kwargs):
        super().__init__(policy, **kwargs)
        if self.schedule != "fixed" or self.is_multi_gpu or self.symmetry or self.rnd:
            raise ValueError("GainPPO supports single-device fixed-schedule training")
        self.auxiliary_coef = auxiliary_coef
        self.latent_beta = latent_beta

    def act(self, obs):
        if self.policy.command_normalization:
            self.require_finite("observations", obs.values())
        actions = super().act(obs)
        if self.policy.command_normalization:
            self.require_finite("actions", (actions,))
        return actions

    def process_env_step(self, obs, rewards, dones, extras):
        if self.policy.command_normalization:
            self.require_finite("observations and rewards", (*obs.values(), rewards))
        return super().process_env_step(obs, rewards, dones, extras)

    @staticmethod
    def require_finite(label, tensors):
        if not torch.stack([tensor.isfinite().all() for tensor in tensors]).all().item():
            raise FloatingPointError(f"Non-finite {label}")

    def update(self):
        sums = {}
        batches = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for index, (obs, actions, old_value, advantage, returns, old_logp, old_mean, old_std, *_) in enumerate(batches):
            mean, velocity, latent, logvar = self.policy.policy_outputs(obs)
            self.policy.update_distribution(mean)
            logp = self.policy.get_actions_log_prob(actions)
            ratio = (logp - old_logp.squeeze(-1)).exp()
            if self.policy.command_normalization:
                self.require_finite("PPO action probability ratio", (ratio,))
            if index == 0:
                ratio_error = (ratio.detach() - 1).abs().max().item()
                if not 0 <= ratio_error <= 0.03:
                    self.report_ratio_failure(obs, actions, old_logp, old_mean, old_std, logp, ratio)
                    raise RuntimeError(f"PPO action probability changed before update: max |ratio-1|={ratio_error}")
            advantage = advantage.squeeze(-1)
            bounded_ratio = ratio.clamp(1 - self.clip_param, 1 + self.clip_param)
            surrogate = -torch.minimum(ratio * advantage, bounded_ratio * advantage).mean()
            value = self.policy.evaluate(obs)
            error = (value - returns).square()
            if self.use_clipped_value_loss:
                bounded = old_value + (value - old_value).clamp(-self.clip_param, self.clip_param)
                error = torch.maximum(error, (bounded - returns).square())
            value_loss = error.mean()
            velocity_mse = F.mse_loss(velocity, obs["velocity_target"])
            logvar = logvar.clamp(-20, 10)
            latent_kl = 0.5 * (latent.square() + logvar.exp() - 1 - logvar).sum(-1).mean()
            entropy = self.policy.entropy.mean()
            loss = (surrogate + self.value_loss_coef * value_loss - self.entropy_coef * entropy
                    + self.auxiliary_coef * (velocity_mse + self.latent_beta * latent_kl))
            if self.policy.command_normalization:
                self.require_finite("PPO loss", (loss,))
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm,
                                     error_if_nonfinite=bool(self.policy.command_normalization))
            self.optimizer.step()
            values = {"surrogate": surrogate, "value_function": value_loss, "entropy": entropy,
                      "velocity_mse": velocity_mse, "latent_kl": latent_kl,
                      "grad_position": self.gradient_norm(self.policy.position_actor)}
            with torch.no_grad():
                values["ppo_clip_fraction"] = ((ratio - 1).abs() > self.clip_param).float().mean()
                std = self.policy.action_std
                values["policy_kl"] = (torch.log(std / old_std)
                                       + (old_std.square() + (old_mean - mean).square()) / (2 * std.square())
                                       - 0.5).sum(dim=-1).mean()
            split = self.policy.position_dim
            groups = {"position": slice(None, split)}
            if self.policy.gain_actor is not None:
                values["grad_gain"] = self.gradient_norm(self.policy.gain_actor)
                groups["gain"] = slice(split, None)
            for name, group in groups.items():
                values[f"std_{name}"] = self.policy.action_std[0, group].mean()
                values[f"entropy_{name}"] = self.policy.distribution.entropy()[0, group].sum()
            for key, item in values.items():
                sums[key] = sums.get(key, 0) + item.detach()
        self.policy.finish_rollout(self.storage.observations)
        if self.policy.command_normalization:
            self.require_finite("policy parameters or normalization state", self.policy.state_dict().values())
        self.storage.clear()
        updates = self.num_learning_epochs * self.num_mini_batches
        metrics = {key: value.item() / updates for key, value in sums.items()}
        metrics["initial_ratio_max_error"] = ratio_error
        return metrics

    @torch.no_grad()
    def report_ratio_failure(self, obs, actions, old_logp, old_mean, old_std, logp, ratio):
        error = (ratio - 1).abs().nan_to_num(nan=float("inf"))
        row = int(error.argmax())
        sample = obs[row:row + 1]
        action = actions[row]
        archived = Normal(old_mean[row], old_std[row], validate_args=False)
        single_mean = self.policy.policy_outputs(sample)[0][0]
        single = Normal(single_mean, self.policy.action_std[row], validate_args=False)

        def summary(tensor):
            finite = tensor.isfinite()
            return {
                "max_abs_finite": tensor.masked_fill(~finite, 0).abs().max().item(),
                "nonfinite": int((~finite).sum()),
            }

        diagnostics = {
            "sample_index": row,
            "ratio": ratio[row].item(),
            "old_log_prob": old_logp[row].item(),
            "new_log_prob": logp[row].item(),
            "archived_gaussian_log_prob": archived.log_prob(action).sum().item(),
            "single_sample_log_prob": single.log_prob(action).sum().item(),
            "matmul_precision": torch.get_float32_matmul_precision(),
            "action": summary(action),
            "old_mean": summary(old_mean[row]),
            "new_mean": summary(self.policy.action_mean[row]),
            "mean_change": summary(self.policy.action_mean[row] - old_mean[row]),
            "old_std": summary(old_std[row]),
            "new_std": summary(self.policy.action_std[row]),
            "observations": {
                name: {
                    "raw": summary(sample[name]),
                    "normalized": summary(self.policy.frame_norm(sample[name])),
                }
                for name in ("policy", "history")
            },
        }
        print(f"PPO_RATIO_DIAGNOSTICS {json.dumps(diagnostics)}", file=sys.stderr, flush=True)

    @staticmethod
    def gradient_norm(module):
        return torch.stack([p.grad.norm() for p in module.parameters()]).norm()


class GainRunner(OnPolicyRunner):
    def _construct_algorithm(self, obs):
        policy_cfg = dict(self.policy_cfg)
        if policy_cfg.get("command_normalization"):
            manager = self.env.unwrapped.observation_manager
            policy_cfg["command_slices"] = {
                group: command_slice(manager.active_terms[group], manager.group_obs_term_dim[group])
                for group in ("policy", "history", "critic")
            }
        policy = DualActorCritic(obs, **policy_cfg).to(self.device)
        if self.env.num_actions != policy.position_dim + policy.gain_dim:
            raise ValueError("Configured actor output dimensions do not match the environment")
        algorithm = GainPPO(policy, device=self.device, multi_gpu_cfg=self.multi_gpu_cfg, **self.alg_cfg)
        algorithm.init_storage("rl", self.env.num_envs, self.num_steps_per_env, obs, [self.env.num_actions])
        return algorithm


def command_slice(terms, dimensions):
    index = terms.index("command")
    if dimensions[index][-1] != 3:
        raise ValueError("Expected three base velocity command components")
    start = sum(shape[-1] for shape in dimensions[:index])
    return slice(start, start + 3)
