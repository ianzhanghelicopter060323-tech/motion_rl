import unittest

import torch

from g1_gain.gait import REFINEMENT_DEFAULTS, RefinementLandings, refinement_targets


class GaitRefinementTest(unittest.TestCase):
    def setUp(self):
        self.position = torch.zeros((2, 2, 3))
        self.heading = torch.zeros(2)
        self.command = torch.tensor([[1.0, 0.0, 0.0]] * 2)
        self.reset = torch.zeros(2, dtype=torch.bool)
        self.state = RefinementLandings(self.position, REFINEMENT_DEFAULTS)
        self.tick = 0

    def step(self, contacts, count=1):
        contact = torch.tensor(contacts, dtype=torch.bool)
        if contact.ndim == 1:
            contact = contact.expand(2, 2)
        for _ in range(count):
            self.tick += 1
            self.state.advance(self.tick, 0.02, self.position, self.heading, contact, self.command, self.reset)
        return contact

    def test_interpolation_and_gates(self):
        length, period, low, high = refinement_targets(torch.tensor([0.0, 0.75, 3.0]), self.state.table)
        torch.testing.assert_close(length, torch.tensor([0.18, 0.215, 0.38]))
        torch.testing.assert_close(period, torch.tensor([0.36, 0.305, 0.19]))
        torch.testing.assert_close(low, torch.tensor([0.06, 0.065, 0.08]))
        torch.testing.assert_close(high, torch.tensor([0.08, 0.09, 0.14]))
        self.command[:, 0] = 0.0
        self.command[1, 2] = 0.6
        self.step([0, 0], 20)
        self.step([1, 0], 2)
        self.assertTrue((self.state.last_side == -1).all())

    def test_flight_debounce_world_step_and_partial_reset(self):
        self.step([0, 0], 12)
        self.step([1, 0])
        self.assertTrue((self.state.last_side == -1).all())
        self.step([0, 0], 3)
        self.step([1, 0], 2)
        self.assertTrue((self.state.last_side == 0).all())
        self.step([0, 0], 12)
        self.position[:, 1, 1] = 0.25
        self.heading[:] = torch.pi / 2
        self.step([0, 1])
        self.position[:, 1, 1] = 1.0  # Use the position sampled at initial contact.
        self.heading[:] = 0.0
        self.reset[0] = True
        contact = self.step([0, 1])
        torch.testing.assert_close(self.state.length, torch.tensor([0., 1.]))
        totals = self.state.totals.clone()
        self.state.advance(self.tick, 0.02, self.position, self.heading, contact, self.command, self.reset)
        torch.testing.assert_close(self.state.totals, totals)
        torch.testing.assert_close(self.state.last_side, torch.tensor([-1, 1]))

    def test_simultaneous_stopping_and_repeat_contacts(self):
        self.step([0, 0], 12)
        self.step([1, 1], 2)
        self.assertTrue((self.state.last_side == -1).all())
        self.step([0, 0], 12)
        self.step([1, 0], 2)
        self.step([0, 0], 3)
        self.step([1, 0], 2)
        self.assertEqual(self.state.totals[0].item(), 0)
        self.step([0, 0], 3)
        self.position[:, 1, 0] = 0.25
        self.step([0, 1], 2)
        self.assertTrue((self.state.frequency < 0).all())
        self.assertTrue((self.state.length == 0).all())
        self.command[:, 0] = 0.
        self.step([0, 0])
        self.assertTrue(((self.state.clearance_blend > 0) & (self.state.clearance_blend < 1)).all())
        self.assertTrue((self.state.last_side == -1).all())
        self.step([0, 0], 11)
        torch.testing.assert_close(self.state.clearance_blend, torch.zeros(2))
        self.command[:, 0] = 1.
        self.step([0, 0], 12)
        self.step([1, 0], 2)
        self.assertEqual(self.state.totals[0].item(), 2)

    def test_extra_early_contacts_cannot_increase_return(self):
        def rollout(extra):
            self.setUp()
            self.position[:, 1, 0] = 0.25
            self.step([0, 0], 12)
            self.step([1, 0], 2)
            if extra:
                self.step([0, 0], 3)
                self.step([0, 1], 2)
                self.step([0, 0], 3)
                self.step([1, 0], 2)
                self.step([0, 0], 3)
            else:
                self.step([0, 0], 13)
            self.step([0, 1], 2)
            return self.tick, self.state.totals[2:4].sum().item()

        normal_ticks, normal_reward = rollout(False)
        extra_ticks, extra_reward = rollout(True)
        self.assertEqual(normal_ticks, extra_ticks)
        self.assertGreater(normal_reward, 0.)
        self.assertLess(extra_reward, normal_reward)
