"""CPU coverage of the joint task's sampling, inference, monitoring and model selection."""

import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from g1_gain.learning import atomic_checkpoint, atomic_link
from g1_gain.monitor import MotionMonitor, ReviewRules, confirm_review, sample_training_motion
from g1_gain.motion import COMMAND_CYCLE, MotionPhase, motion_gate, phase_period, sample_commands
from go2_gain.learning import DualActorCritic, GainPPO, command_slice

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "script"))
from g1_motion_batch import QUICK, discover, rank


class MotionTest(unittest.TestCase):
    def test_command_mix_bounds_and_sequences(self):
        self.assertEqual(Counter(COMMAND_CYCLE), {0: 3, 1: 2, 2: 2, 3: 3, 4: 5, 5: 2, 6: 3})
        self.assertEqual(COMMAND_CYCLE[:3], (0, 1, 0))
        self.assertIn((3, 2), list(zip(COMMAND_CYCLE, COMMAND_CYCLE[1:])))
        categories = torch.arange(7).repeat_interleave(64)
        values = sample_commands(categories, torch.rand(len(categories), 3, generator=torch.Generator().manual_seed(10)))
        self.assertTrue((values[:, 1] == 0).all())
        self.assertTrue((values[:, 0] >= 0).all() and (values[:, 0] <= 2).all())
        torch.testing.assert_close(values[::64, 0][:4], torch.tensor([0.0, 0.5, 1.0, 2.0]))
        turn = values[categories == 5]
        self.assertTrue((turn[:, 0] == 0).all() and (turn[:, 2].abs() >= 0.25).all())
        arc = values[categories == 6]
        self.assertTrue((arc[:, 2].abs() <= 1 - 0.3 * arc[:, 0]).all())
        self.assertTrue((arc[:, 2] < 0).any() and (arc[:, 2] > 0).any())

    def test_phase_integrates_once_and_resets_locally(self):
        state = MotionPhase(torch.zeros(3))
        command = torch.tensor([[0.0, 0, 0], [0.0, 0, -1], [2.0, 0, 0]])
        torch.testing.assert_close(motion_gate(command), torch.tensor([0., 1., 1.]))
        torch.testing.assert_close(phase_period(command, "fixed", (1.2, 0.8)), torch.full((3,), 0.8))
        state.advance(1, command, 0.02, "adaptive", (1.2, 0.8))
        state.advance(1, command, 0.02, "adaptive", (1.2, 0.8))
        torch.testing.assert_close(state.phase, torch.tensor([0., 0.025, 0.025]))
        command[1, 2] = 0
        command[2, 0] = 1
        state.advance(2, command, 0.02, "adaptive", (1.2, 0.8))
        torch.testing.assert_close(state.phase, torch.tensor([0., 0.025, 0.045]))
        self.assertGreater(float(state.gate[1]), 0)
        state.reset(torch.tensor([False, False, True]))
        torch.testing.assert_close(state.phase, torch.tensor([0., 0.025, 0.]))

    def test_fixed_slot_bypasses_running_stats_in_every_observation_group(self):
        slot = command_slice(["gravity", "command", "phase"], [(3,), (3,), (2,)])
        inputs = {"policy": torch.zeros(4, 8), "history": torch.zeros(4, 5, 8),
                  "critic": torch.zeros(4, 10), "velocity_target": torch.zeros(4, 3)}
        params = dict(actor_hidden_dims=[8], critic_hidden_dims=[8], estimator_hidden_dims=[8],
                      latent_dim=2, position_std=1., gain_std=.25,
                      command_slices={group: slot for group in ("policy", "history", "critic")})
        policy = DualActorCritic(inputs, command_normalization="fixed", **params)
        dynamic = DualActorCritic(inputs, command_normalization="dynamic", **params)
        expected = torch.tensor([[0., 0., 0.], [.25, 0., -.5], [.5, 0., .5], [1., 0., 1.]])
        raw = expected * torch.tensor([2., 1., 1.])
        for group in policy.command_slices:
            view = raw[:, None, :] if group == "history" else raw
            inputs[group][..., slot] = view
            normalized = policy.transform_observations(inputs[group], group)[..., slot]
            expected_group = expected[:, None, :] if group == "history" else expected
            torch.testing.assert_close(normalized, expected_group.expand_as(normalized))
        self.assertFalse(torch.equal(dynamic.normalize_frames(inputs["policy"])[..., slot], expected))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_0.pt"
            alias = Path(tmp) / "latest.pt"
            state = {"rows": [{"updates": 1}], "best_train": 0.5}
            atomic_checkpoint(path, {"model_state_dict": policy.state_dict(), "iter": 0,
                                     "infos": {"motion_monitor": state}})
            atomic_link(path, alias)
            checkpoint = torch.load(alias, weights_only=True)
            resumed = DualActorCritic(inputs, command_normalization="fixed", **params)
            resumed.load_state_dict(checkpoint["model_state_dict"])
            torch.testing.assert_close(resumed.act_inference(inputs), policy.act_inference(inputs))
            self.assertEqual(checkpoint["infos"]["motion_monitor"], state)
            models, rejected = discover(Path(tmp), lambda p: torch.load(p, weights_only=True)["iter"])
            self.assertFalse(rejected)
            self.assertEqual(len(models), 1)
            self.assertEqual(models[0]["aliases"], [str(alias)])

    def test_protection_deduplication_and_collapse(self):
        rules = ReviewRules(protection_updates=5, check_interval=1, trend_updates=3, bad_windows=3,
                            min_samples_per_class=1)
        monitor = MotionMonitor(rules)

        def row(i, error=0.8, length=1., contacts=0, count=4):
            return {"updates": i, "totals": [[count, count * error**2, count * error**2, 0, 0]] * 7,
                    "episodes": 10, "contacts": contacts, "length_fraction": length, "reward": 1.}

        for t in range(1, 5):
            self.assertIsNone(monitor.update(row(t))[0])
        self.assertEqual(monitor.update(row(5))[0], "long_low_performance")
        self.assertIsNone(monitor.update(row(6))[0])
        self.assertIsNone(monitor.update(row(7, count=0))[0])
        resumed = MotionMonitor(rules, monitor.state)
        self.assertIsNone(resumed.update(row(8, error=.2))[0])
        self.assertEqual(resumed.update(row(9, length=.2, contacts=9))[0], "collapse")
        self.assertIsNone(resumed.update(row(10, length=.2, contacts=9))[0])
        self.assertTrue(confirm_review({"results": {n: {"completed": 0} for n in
                        (*QUICK, "turn_left", "turn_right", "arc_left", "arc_right")}}, 32, .45, "collapse"))
        with self.assertRaises(FloatingPointError):
            GainPPO.require_finite("test observations", (torch.tensor(float("nan")),))

    def test_logging_counts_only_torso_contacts_that_terminate_this_step(self):
        zero = torch.zeros(2, 3)
        term = SimpleNamespace(category=torch.tensor([0, 1]), command=zero)
        robot = SimpleNamespace(data=SimpleNamespace(root_lin_vel_b=zero, root_ang_vel_w=zero))
        env = SimpleNamespace(scene={"robot": robot}, command_manager=SimpleNamespace(get_term=lambda _: term),
                              termination_manager=SimpleNamespace(get_term=lambda _: torch.tensor([True, True])),
                              reset_terminated=torch.tensor([False, True]), reset_time_outs=torch.tensor([False, False]))
        sample_training_motion(env)
        torch.testing.assert_close(env.g1_motion_totals[:2, 3:], torch.tensor([[0., 0.], [1., 1.]]))

    def test_failed_checkpoint_write_keeps_last_valid_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_0.pt"
            atomic_checkpoint(path, {"iter": 0})
            with patch("g1_gain.learning.torch.save", side_effect=OSError("test disk write failure")):
                with self.assertRaises(OSError):
                    atomic_checkpoint(path, {"iter": 1})
            self.assertEqual(torch.load(path, weights_only=True)["iter"], 0)
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_ranking_prefers_completion_and_excludes_missing_scenes(self):
        def candidate(i, completed, error):
            stats = {"completed": completed, "vx_rmse_m_s": error, "yaw_rmse_rad_s": 0.,
                     "net_xy_displacement_m": [error]}
            return {"sha256": str(i), "path": f"model_{i}.pt", "iteration": i,
                    "results": dict.fromkeys(QUICK, stats)}

        missing = candidate(0, 32, 0.01)
        missing["results"].pop(QUICK[-1])
        result = rank([missing, candidate(5, 32, .5), candidate(3, 32, .5), candidate(2, 31, .001)], QUICK, 32)
        self.assertEqual([r["iteration"] for r in result], [3, 5, 2])
