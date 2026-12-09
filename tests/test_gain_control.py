"""CPU contract for the 36-dimensional control interface."""

import unittest

import torch

from go2_gain.control import joint_setpoints


class GainControlTest(unittest.TestCase):
    def setUp(self):
        self.actions = torch.zeros(2, 36)
        self.default = torch.linspace(-1, 1, 12).repeat(2, 1)
        self.base_kp = torch.full_like(self.default, 25)
        self.base_kd = torch.full_like(self.default, 0.5)

    def targets(self):
        return joint_setpoints(self.actions, self.default, self.base_kp, self.base_kd,
                              0.25, 0.5, (1, 60), (0.05, 4))

    def test_fixed_and_single_joint_requested_torque(self):
        self.actions[:, :12] = 0.8
        q, dq = self.default, 0.3 * torch.ones_like(self.default)
        expected_target = self.default + 0.2
        baseline = self.base_kp * (expected_target - q) - self.base_kd * dq
        target, kp, kd = self.targets()
        torch.testing.assert_close(kp * (target - q) - kd * dq, baseline)
        for offset, delta in ((12, 0.2), (24, -0.3)):
            self.actions[:, 12:] = 0
            self.actions[1, offset + 7] = 2.0
            target, kp, kd = self.targets()
            expected = baseline.clone()
            expected[1, 7] += delta
            torch.testing.assert_close(kp * (target - q) - kd * dq, expected)

    def test_bounds_and_repeatable_mapping(self):
        self.actions[0, 12:24] = -500
        self.actions[1, 12:24] = 500
        self.actions[0, 24:] = 500
        self.actions[1, 24:] = -500
        raw = self.actions.clone()
        for _ in range(2):
            _, kp, kd = self.targets()
            torch.testing.assert_close(kp[:, 0], torch.tensor([1., 60.]))
            torch.testing.assert_close(kd[:, 0], torch.tensor([4., 0.05]))
        torch.testing.assert_close(raw, self.actions)


if __name__ == "__main__":
    unittest.main()
