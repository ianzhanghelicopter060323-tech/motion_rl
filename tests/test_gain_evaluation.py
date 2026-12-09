"""Validate first-episode pooling, reset masking and terminal-step accounting on CPU."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from go2_gain.evaluation import FirstEpisodes, compare_with_go1_nc


class EvaluationTest(unittest.TestCase):
    def test_go1_nc_comparison_only_for_published_speeds(self):
        values = {"speed_rmse_m_s": 0.20, "mean_abs_torque_nm": 3.0, "mean_joint_power_w": 5.0}
        rows = compare_with_go1_nc([{"command_m_s": v, **values} for v in (1.0, 2.0, 1.5)])
        self.assertEqual([r["go1_nc"] for r in rows[:6]], [0.1677, 2.8549, 4.9225, 0.2223, 3.8447, 11.7928])
        for r in rows[:6]:
            self.assertAlmostEqual(r["go2_minus_go1_nc"], values[r["metric"]] - r["go1_nc"])
        for r in rows[6:]:
            self.assertEqual(r["go2"], values[r["metric"]])
            self.assertIsNone(r["go1_nc"])
            self.assertIsNone(r["go2_minus_go1_nc"])

    def test_terminal_samples_and_pooled_denominator(self):
        stats = FirstEpisodes(num_envs=3, horizon=2, dt=0.02, command=2.0)
        stats.update(np.array([0., 1., 2.]), np.full(3, 2.), np.array([1., 2., 3.]),
                     np.array([7., 8., 9.]), np.array([True, False, False]), np.zeros(3, bool))
        stats.update(np.array([np.nan, 1., 2.]), np.array([0., 2., 2.]), np.array([np.nan, 4., 5.]),
                     np.array([np.nan, 10., 11.]), np.array([False, False, True]), np.ones(3, bool))
        summary, episodes = stats.results()
        self.assertEqual(summary["falls"], 2)
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(summary["steps"], 5)
        self.assertAlmostEqual(summary["speed_rmse_m_s"], math.sqrt(6/5))
        self.assertAlmostEqual(summary["mean_abs_torque_nm"], 3.)
        self.assertAlmostEqual(summary["mean_joint_power_w"], 9.)
        self.assertAlmostEqual(summary["mean_duration_s"], 0.1/3)
        self.assertEqual([e["fell"] for e in episodes], [True, False, True])
        self.assertEqual([e["duration_s"] for e in episodes], [0.02, 0.04, 0.04])

    def test_wrong_command_and_incomplete_collection(self):
        stats = FirstEpisodes(1, 10, 0.02, 1.)
        z = np.zeros(1)
        flag = np.zeros(1, bool)
        with self.assertRaisesRegex(ValueError, "requested"):
            stats.update(z, z, z, z, flag, flag)
        with self.assertRaisesRegex(RuntimeError, "before all"):
            stats.results()


if __name__ == "__main__":
    unittest.main()
