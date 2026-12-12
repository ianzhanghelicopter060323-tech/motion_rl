"""CPU regressions for independent support histories and gait diagnostics."""

import math
import unittest
from types import SimpleNamespace

import torch

from g1_gain.evaluation import GaitMetrics, first_sustained_drop
from g1_gain.gait import landing_progress, phase_observation
from g1_gain.rewards import SupportTracker, feet_alternation


class GaitTest(unittest.TestCase):
    def setUp(self):
        self.tracker = SupportTracker(2, "cpu", 0.02)
        self.moving = torch.ones(2, dtype=torch.bool)
        self.left = torch.tensor([[True, False], [True, False]])
        self.right = ~self.left

    def advance(self, contact, steps):
        return torch.stack([self.tracker.update(contact, self.moving)[2] for _ in range(steps)])

    def test_switch_confirmed_once_and_reset_is_per_robot(self):
        self.assertEqual(self.advance(self.left, 13).sum(), 0)
        self.advance(self.left | self.right, 2)
        self.tracker.reset(torch.tensor([1]))
        bonus = self.advance(self.right, 12)
        expected = torch.zeros_like(bonus)
        expected[3, 0] = 1
        torch.testing.assert_close(bonus, expected)

    def test_repeated_stance_flight_stop_and_brief_contacts(self):
        self.advance(self.left, 10)
        self.assertEqual(self.advance(self.right, 3).sum(), 0)
        self.assertEqual(self.advance(self.left, 7).sum(), 0)
        self.moving[0] = False
        self.advance(torch.tensor([[True, True], [False, False]]), 1)
        self.moving[:] = True
        self.assertEqual(self.advance(self.right, 6).sum(), 0)

    def test_weight_is_per_event_and_stationary_command_is_excluded(self):
        sensor = SimpleNamespace(data=SimpleNamespace())
        term = SimpleNamespace(support=self.tracker, foot_ids=[0, 1])
        env = SimpleNamespace(
            step_dt=0.02, scene=SimpleNamespace(sensors={"contact_forces": sensor}),
            action_manager=SimpleNamespace(get_term=lambda name: term),
            command_manager=SimpleNamespace(get_command=lambda name: torch.tensor([[0.5, 0], [0, 0]])),
        )
        reward = torch.zeros(2)
        for contact in [self.left] * 10 + [self.right] * 10:
            sensor.data.current_contact_time = contact.float()
            reward += feet_alternation(env) * 0.02 * env.step_dt
        torch.testing.assert_close(reward, torch.tensor([0.016, 0.0]))
        self.tracker.reset()
        torch.testing.assert_close(self.tracker.completed_bonus * 0.02, reward)

    def test_sustained_drop_excludes_missing_iterations_and_short_dips(self):
        history = {1: 1, 2: 1, 3: 5, 4: 1, 5: 1, 7: 1, 8: 1, 9: 1}
        self.assertEqual(first_sustained_drop(history, 1, 3, 3), 7)
        self.assertIsNone(first_sustained_drop(history, 1, 3, 4))

    def test_opposite_limps_do_not_cancel_or_count_after_reset(self):
        metrics = GaitMetrics(2, "cpu", 0.02)
        for _ in range(5):
            metrics.update(torch.tensor([[True, False], [False, True]]), self.moving)
        metrics.update(torch.zeros_like(self.left), torch.tensor([False, True]))
        result = metrics.summary(11)
        self.assertEqual(result["mean_single_support_asymmetry"], 1)
        self.assertIsNone(result["alternation_rate"])
        self.assertAlmostEqual(result["flight_fraction"], 1 / 11)

    def test_landing_progress_excludes_short_and_simultaneous_contacts(self):
        position = torch.zeros(4, 2, 3)
        position[:, 0, 1] = 0.2
        heading = torch.full((4,), math.pi / 2)
        command = torch.tensor([[0.5, 0.0], [0.5, 0.0], [0.5, 0.0], [0.0, 0.0]])
        contact = torch.ones(4, 2, dtype=torch.bool)
        touchdown = torch.tensor([[True, False], [True, True], [True, False], [True, False]])
        air_time = torch.tensor([[0.2, 0.0], [0.2, 0.2], [0.04, 0.0], [0.2, 0.0]])
        landing, lead = landing_progress(position, heading, command, command.norm(dim=1),
                                         contact, touchdown, air_time)
        self.assertEqual(landing.nonzero().tolist(), [[0, 0]])
        torch.testing.assert_close(lead[0], torch.tensor([0.2, -0.2]))
        metrics = GaitMetrics(4, "cpu", 0.02)
        metrics.update(contact, torch.ones(4, dtype=torch.bool), (landing, -lead))
        self.assertEqual(metrics.summary(4)["foot_overtake_rate"], 0.0)

    def test_phase_clock_wraps_at_period(self):
        env = SimpleNamespace(episode_length_buf=torch.tensor([0, 10, 20, 40]), step_dt=0.02)
        expected = torch.tensor([[0., 1.], [1., 0.], [0., -1.], [0., 1.]])
        torch.testing.assert_close(phase_observation(env), expected, atol=1e-6, rtol=0)
