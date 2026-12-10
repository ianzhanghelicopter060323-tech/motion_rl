"""Exercise branch selection without starting the simulator."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "script"))
import train_gain
import train_gain_branches as branches


def results(power=(5., 20.), rmse=(.1, .2), completed=(32, 32)):
    return {
        speed: {"completed": count, "num_envs": 32, "speed_rmse_m_s": error,
                "mean_joint_power_w": watts}
        for speed, count, error, watts in zip(branches.SPEEDS, completed, rmse, power)
    }


class BranchTrainingTest(unittest.TestCase):
    def test_zero_entropy_default_and_explicit_override(self):
        parser = train_gain.training_parser()
        self.assertEqual(parser.parse_args(["--resume", "model_90.pt"]).entropy_coef, 0)
        self.assertEqual(parser.parse_args(["--entropy-coef", "0.001"]).entropy_coef, .001)

    def test_rank_requires_both_speeds_and_equal_weights_relative_power(self):
        reference = results()
        self.assertIsNone(branches.rank(results(completed=(32, 31)), reference, .1))
        self.assertIsNone(branches.rank(results(rmse=(.1, .23)), reference, .1))
        candidate = results(power=(4., 22.))
        self.assertAlmostEqual(branches.rank(candidate, reference, .1)[0], .95)

    def test_pause_and_resume_from_best_with_separate_iteration_budgets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = root / "model_90.pt"
            reference.touch()
            args = SimpleNamespace(
                reference=reference, output_dir=root / "experiment",
                max_iterations=5, eval_interval=1, patience=2, rmse_margin=.1,
                power_regression=.1, seed=42,
            )
            train_calls = []

            def train(_, checkpoint, stop, directory):
                directory.mkdir(parents=True)
                model = directory / f"model_{stop}.pt"
                model.touch()
                train_calls.append((directory.parent.name, checkpoint, stop))
                return model

            def evaluate(_, checkpoint, directory):
                directory.mkdir()
                if checkpoint == reference:
                    return results()
                if checkpoint.name == "model_0.pt":
                    return results(power=(4.5, 19.))
                if checkpoint.parent.parent.name == "main":
                    return results(completed=(32, 30))
                return results(power=(4., 18.))

            with patch.object(branches, "train_segment", side_effect=train), \
                 patch.object(branches, "evaluate", side_effect=evaluate):
                branches.run(args)
            state = json.loads((args.output_dir / "progress.json").read_text())
            self.assertEqual(train_calls[0], ("main", None, 0))
            self.assertEqual(train_calls[3], ("recovery", args.output_dir / "main/to_0000/model_0.pt", 1))
            self.assertEqual([(branch, stop) for branch, _, stop in train_calls], [
                ("main", 0), ("main", 1), ("main", 2),
                ("recovery", 1), ("recovery", 2), ("recovery", 3), ("recovery", 4),
            ])
            self.assertEqual([branch["status"] for branch in state["branches"]],
                             ["paused_for_regression", "budget_reached"])
            self.assertEqual(state["ppo_updates"], 7)
            self.assertTrue(Path(state["branches"][0]["latest"]).is_file())
            best = json.loads((args.output_dir / "best.json").read_text())
            self.assertEqual(Path(best["checkpoint"]).parent.parent.name, "recovery")


if __name__ == "__main__":
    unittest.main()
