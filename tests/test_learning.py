"""CPU acceptance against the real rsl_rl runner, optimizer and storage."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from tensordict import TensorDict

from go2_gain.learning import GainRunner, runner_config


class SyntheticEnv:
    device = "cpu"
    num_envs = 8
    num_actions = 36

    def get_observations(self):
        frames = torch.randn(self.num_envs, 5, 69)
        return TensorDict({"policy": frames[:, -1], "history": frames,
                           "critic": torch.randn(self.num_envs, 72),
                           "velocity_target": torch.randn(self.num_envs, 3)}, [self.num_envs])

    def step(self, actions):
        reward = -actions.square().mean(-1)
        return self.get_observations(), reward, torch.zeros_like(reward), {}


class LearningTest(unittest.TestCase):
    def test_zero_entropy_default_and_explicit_override(self):
        scripts = Path(__file__).resolve().parents[1] / "script"
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            from train_gain import training_parser

        parser = training_parser()
        self.assertEqual(parser.parse_args(["--resume", "model_90.pt"]).entropy_coef, 0)
        self.assertEqual(parser.parse_args(["--entropy-coef", "0.001"]).entropy_coef, .001)

    def test_large_observations_are_clipped_before_the_networks(self):
        env = SyntheticEnv()
        policy = GainRunner(env, runner_config(), None, "cpu").alg.policy
        obs = env.get_observations()
        for key in ("policy", "history", "critic"):
            obs[key].fill_(1e8)
            obs[key][..., 0] = -1e8

        seen = {}

        def capture(name):
            def record(module, args):
                seen[name] = args[0].clone()
            return record

        handles = [
            network.register_forward_pre_hook(capture(name))
            for name, network in (
                ("history", policy.estimator),
                ("policy", policy.position_actor),
                ("critic", policy.critic),
            )
        ]
        try:
            with torch.no_grad():
                self.assertTrue(torch.isfinite(policy.act_inference(obs)).all())
                self.assertTrue(torch.isfinite(policy.evaluate(obs)).all())
        finally:
            for handle in handles:
                handle.remove()

        for key, observed in seen.items():
            raw = obs[key].flatten(1)
            # Actor features append estimator outputs after the normalized policy frame.
            torch.testing.assert_close(observed[:, :raw.shape[1]], raw.sign() * 10)

    def test_g1_mean_guard_is_shared_by_rollout_ppo_and_inference(self):
        from g1_gain.learning import configure_policy_mean_limits

        env = SyntheticEnv()
        obs = env.get_observations()
        cfg = runner_config()
        configure_policy_mean_limits(cfg)
        policy = GainRunner(env, cfg, None, "cpu").alg.policy
        with torch.no_grad():
            policy.position_actor[-1].weight.zero_()
            policy.position_actor[-1].bias.fill_(15257.0)
            policy.gain_actor[-1].bias.fill_(-15257.0)
            actions = policy.act(obs)
            old_logp = policy.get_actions_log_prob(actions)
            expected = torch.cat((torch.full((8, 12), 16.0), torch.full((8, 24), -256.0)), dim=-1)
            torch.testing.assert_close(policy.action_mean, expected)
            torch.testing.assert_close(policy.act_inference(obs), expected)
            policy.update_distribution(policy.policy_outputs(obs[:4])[0])
            torch.testing.assert_close(policy.get_actions_log_prob(actions[:4]), old_logp[:4])

    def test_ppo_uses_rollout_batch_shape_and_keeps_gradients(self):
        env = SyntheticEnv()
        cfg = runner_config()
        cfg["algorithm"]["match_rollout_batch"] = True
        algorithm = GainRunner(env, cfg, None, "cpu").alg
        obs = torch.cat((env.get_observations(), env.get_observations()[:3]))
        policy = algorithm.policy
        with torch.no_grad():
            reference = torch.cat([policy.policy_outputs(batch)[0] for batch in obs.split(env.num_envs)])
        with patch.object(policy, "policy_outputs", wraps=policy.policy_outputs) as forward:
            action_means, *_ = algorithm.minibatch_policy_outputs(obs)
        self.assertEqual([len(call.args[0]) for call in forward.call_args_list], [8, 8])
        torch.testing.assert_close(action_means, reference)
        action_means.sum().backward()
        self.assertGreater(policy.position_actor[-1].weight.grad.abs().sum().item(), 0)

    def test_ppo_and_reload(self):
        torch.manual_seed(42)
        cfg = runner_config()
        cfg["num_steps_per_env"] = 4
        cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=2)
        env = SyntheticEnv()
        obs = env.get_observations()
        with tempfile.TemporaryDirectory() as temp:
            runner = GainRunner(env, cfg, temp, "cpu")
            # Local CPU installations need no TensorBoard service or package.
            runner.writer = Mock()
            runner.logger_type = "tensorboard"
            policy = runner.alg.policy
            with torch.no_grad():
                actions = policy.act(obs)
                old = policy.get_actions_log_prob(actions)
                logp = policy.distribution.log_prob(actions)
                torch.testing.assert_close(old, logp[:, :12].sum(-1) + logp[:, 12:].sum(-1))
                policy.act(obs)
                torch.testing.assert_close((policy.get_actions_log_prob(actions) - old).exp(), torch.ones_like(old))
            # A position policy loss alone reaches the latent mean head.
            policy.act_inference(obs)[:, :12].sum().backward()
            self.assertGreater(policy.estimator[-1].weight.grad[3:3 + policy.latent_dim].abs().sum(), 0)
            modules = (policy.position_actor, policy.gain_actor, policy.estimator, policy.critic)
            old_weights = [m[-1].weight.detach().clone() for m in modules]
            runner.learn(1)
            for module, previous in zip(modules, old_weights):
                self.assertTrue(torch.isfinite(module[-1].weight).all())
                self.assertFalse(torch.equal(previous, module[-1].weight))
            inference_obs = obs.select("policy", "history")
            reference = runner.get_inference_policy()(inference_obs)
            runner2 = GainRunner(env, cfg, temp, "cpu")
            runner2.load(str(Path(temp) / "model_0.pt"), map_location="cpu")
            torch.testing.assert_close(runner2.get_inference_policy()(inference_obs), reference, rtol=0, atol=0)
            self.assertGreater(len(runner2.alg.optimizer.state), 0)
            self.assertEqual(runner2.alg.policy.frame_norm.count.item(), 32)
            runner2.writer = Mock()
            runner2.logger_type = "tensorboard"
            runner2.current_learning_iteration += 1
            runner2.learn(1)
            self.assertTrue((Path(temp) / "model_1.pt").is_file())
            self.assertEqual(runner2.alg.policy.frame_norm.count.item(), 64)


if __name__ == "__main__":
    unittest.main()
