"""Exercise the real Isaac Lab v2.3 Python DC motor on CPU with a two-env fake scene.

Set ISAACLAB_PATH to an IsaacLab checkout (default: ../IsaacLab). The fixture
replaces the simulator/manager bindings only. No USD, PhysX, or Kit is launched.
"""

import importlib.util
import os
import pickle
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from go2_gain.rewards import effective_action_rate


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


class ActionBinding:
    def __init__(self, cfg, env):
        self.cfg = cfg
        self._asset = env.scene[cfg.asset_name]
        self.num_envs = env.num_envs
        self.device = env.device


class ActuatorPathTest(unittest.TestCase):
    def test_legacy_reward_reference_resolves(self):
        scripts = Path(__file__).resolve().parents[1] / "script"
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            # Standard global reference used by the prior cloudpickle environment.
            reward = pickle.loads(b"caction_rate_ablation\neffective_action_rate\n.")
        self.assertIs(reward, effective_action_rate)

    def test_substeps_reset_and_terminal_snapshot(self):
        root = Path(__file__).resolve().parents[1]
        lab = Path(os.environ.get("ISAACLAB_PATH", root.parent / "IsaacLab"))
        source = lab / "source/isaaclab/isaaclab"
        if not source.is_dir():
            self.skipTest("Set ISAACLAB_PATH to the Isaac Lab v2.3.0 checkout")
        names = ["omni", "omni.log", "isaaclab", "isaaclab.utils", "isaaclab.utils.string",
                 "isaaclab.actuators", "isaaclab.managers"]
        modules = {name: ModuleType(name) for name in names}
        with patch.dict(sys.modules, modules):
            utils = modules["isaaclab.utils"]
            utils.DelayBuffer = utils.LinearInterpolation = object  # unused by DCMotor
            modules["isaaclab"].utils = utils
            modules["isaaclab.managers"].ActionTerm = ActionBinding
            types = load_module("isaaclab.utils.types", source / "utils/types.py")
            load_module("isaaclab.actuators.actuator_base", source / "actuators/actuator_base.py")
            models = load_module("isaaclab.actuators.actuator_pd", source / "actuators/actuator_pd.py")
            modules["isaaclab.actuators"].DCMotor = models.DCMotor
            action = load_module("go2_gain.action", root / "src/go2_gain/action.py")
            self.exercise(action, models.DCMotor, types.ArticulationActions)

    def exercise(self, action, stock_motor, command_type):
        motor_cfg = SimpleNamespace(
            stiffness=25., damping=0.5, velocity_limit=30., effort_limit=23.5,
            saturation_effort=23.5, velocity_limit_sim=None, effort_limit_sim=None,
            armature=None, friction=None, dynamic_friction=None, viscous_friction=None,
        )
        names = [f"joint_{i}" for i in range(12)]
        args = (motor_cfg, names, slice(None), 2, "cpu")
        motor, stock = action.MeasuredDCMotor(*args), stock_motor(*args)
        q = torch.zeros(2, 12)
        zeros = torch.zeros_like(q)
        joint_limits = torch.stack((q - 2, q + 2), dim=-1)
        joint_limits[1, 7] = torch.tensor([-1.0, 1.8])
        robot = SimpleNamespace(
            data=SimpleNamespace(default_joint_pos=q.clone(), root_lin_vel_b=torch.ones(2, 3),
                                 soft_joint_pos_limits=joint_limits),
            joint_names=names, num_joints=12, actuators={"base_legs": motor},
        )
        robot.set_joint_position_target = lambda target: setattr(robot, "target", target.clone())
        cfg = SimpleNamespace(asset_name="robot", pos_scale=.25, gain_scale=.5, kp_range=(1,60), kd_range=(.05,4))
        env = SimpleNamespace(scene={"robot": robot}, num_envs=2, device="cpu", extras={},
                              cfg=SimpleNamespace(collect_gain_metrics=True))
        term = action.JointGainAction(cfg, env)
        env.action_manager = SimpleNamespace(get_term=lambda name: term)
        env.command_manager = SimpleNamespace(get_command=lambda name: torch.ones(2, 3))
        raw = torch.zeros(2, 36)
        raw[:, :12] = .8
        term.process_actions(raw)
        term.apply_actions()
        dq = torch.ones_like(q)
        motor.compute(command_type(robot.target, zeros, zeros), q, dq)
        stock.compute(command_type(q + .2, zeros, zeros), q, dq)
        torch.testing.assert_close(motor.computed_effort, stock.computed_effort)
        torch.testing.assert_close(motor.applied_effort, stock.applied_effort)

        # Change P and D in different rows/joints. Force saturation in another joint.
        raw[0, 13] = 2
        raw[1, 26] = 2
        raw[0, 8] = -1e7
        raw[1, 7] = 1e7
        term.process_actions(raw)
        torch.testing.assert_close(term.raw_actions, raw)
        self.assertAlmostEqual(term.q_ref[0, 8].item(), -2.0)
        self.assertAlmostEqual(term.q_ref[1, 7].item(), 1.8)
        powers, torques = [], []
        for velocity in (1., 10.):
            dq.fill_(velocity)
            term.apply_actions()
            motor.compute(command_type(robot.target, zeros, zeros), q, dq)
            stock.compute(command_type(robot.target, zeros, zeros), q, dq)
            expected = stock.computed_effort.clone()
            expected[0, 1] += .2
            expected[1, 2] -= velocity
            torch.testing.assert_close(motor.computed_effort, expected)
            self.assertGreater(expected[1, 7], motor.applied_effort[1, 7])
            self.assertAlmostEqual(motor.applied_effort[1, 7].item(), 23.5 * (1 - velocity/30), places=4)
            powers.append((motor.applied_effort * dq).abs().mean(1))
            torques.append(motor.applied_effort.abs().mean(1))
        action.joint_power(env)
        snapshot = env.extras["gain_metrics"]
        torch.testing.assert_close(snapshot["mean_joint_power"], torch.stack(powers).mean(0))
        torch.testing.assert_close(snapshot["mean_abs_torque"], torch.stack(torques).mean(0))
        term.reset(torch.tensor([0]))
        self.assertEqual(motor.stiffness[0, 1], 25.)
        self.assertEqual(snapshot["kp"][0, 1], 26.)
        self.assertEqual(motor.damping[1, 2], 1.5)
        self.assertEqual(term.raw_actions[0].abs().sum(), 0)
        self.assertEqual(term.raw_actions[1, 26], 2.)
        term.process_actions(torch.zeros_like(raw))
        self.assertEqual(motor.substeps, 0)
        self.assertEqual(motor.power_sum.sum(), 0)

        previous = torch.zeros_like(raw)
        previous[0, 0], previous[0, 24] = 100, 10
        current = previous.clone()
        current[0, 0], current[0, 24] = 200, 30
        current[1, 0], current[1, 12], current[1, 24] = .5, 1, 2
        term.process_actions(previous)
        term.process_actions(current)
        # Same saturated target and damping incur zero cost. Inside the physical
        # limits the cost equals the squared difference in the sampled actions.
        torch.testing.assert_close(effective_action_rate(env), torch.tensor([0., 5.25]))
        torch.testing.assert_close(term.raw_actions, current)
        executed = action.last_executed_action(env)
        self.assertEqual(executed.shape, raw.shape)
        torch.testing.assert_close(executed[1], current[1])
        self.assertEqual(executed[0, 0].item(), 8.)
        self.assertEqual(executed[0, 24].item(), 7.)
        term.reset(torch.tensor([1]))
        torch.testing.assert_close(action.last_executed_action(env)[1], torch.zeros(36))
        torch.testing.assert_close(effective_action_rate(env), torch.zeros(2))
        current[0, 12] = 1e7
        term.process_actions(current)
        self.assertEqual(action.last_executed_action(env)[0, 12].item(), 70.)

        # Opposite requests in two environments test both directions of the cap.
        cfg.gain_rate_limit = (1., .125)
        term.reset()
        requested = torch.zeros_like(raw)
        requested[:, 12] = requested[:, 24] = torch.tensor([20., -20.])
        for step in (1, 2):
            term.process_actions(requested)
            torch.testing.assert_close(motor.stiffness[:, 0], torch.tensor([25. + step, 25. - step]))
            torch.testing.assert_close(motor.damping[:, 0], torch.tensor([.5 + .125 * step, .5 - .125 * step]))
            torch.testing.assert_close(effective_action_rate(env), torch.full((2,), 4.0625))
            torch.testing.assert_close(term.raw_actions, requested)
        torch.testing.assert_close(action.last_executed_action(env)[:, 12], torch.tensor([4., -4.]))
        term.reset(torch.tensor([0]))
        term.process_actions(requested)
        torch.testing.assert_close(motor.stiffness[:, 0], torch.tensor([26., 22.]))


if __name__ == "__main__":
    unittest.main()
