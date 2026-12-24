"""Local CPU unit tests for M2-B IsaacG1MudAdapter (disturbance merge, duplicate guard, origins, partial reset)."""

from __future__ import annotations

import py_compile
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mud_GPU_env.isaac_adapter import FOOT_BODY_NAMES, IsaacG1MudAdapter
from mud_GPU_env.params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL


@dataclass
class _FakeRobotData:
    body_link_pos_w: torch.Tensor
    body_link_quat_w: torch.Tensor
    body_com_pos_w: torch.Tensor
    body_com_lin_vel_w: torch.Tensor
    body_com_ang_vel_w: torch.Tensor


class _FakeG1Articulation:
    """Minimal protocol stub mirroring Isaac Lab Articulation wrench buffers for CPU unit tests."""

    def __init__(self, num_envs: int = 2):
        self.num_instances = num_envs
        self.device = torch.device("cpu")
        self.body_names: List[str] = ["pelvis", FOOT_BODY_NAMES[0], FOOT_BODY_NAMES[1]]
        nb = len(self.body_names)
        self._external_force_b = torch.zeros((num_envs, nb, 3), dtype=torch.float32)
        self._external_torque_b = torch.zeros((num_envs, nb, 3), dtype=torch.float32)
        self.has_external_wrench = False
        self._use_global_wrench_frame = False
        self.data = _FakeRobotData(
            body_link_pos_w=torch.zeros((num_envs, nb, 3), dtype=torch.float32),
            body_link_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0]] * nb] * num_envs, dtype=torch.float32),
            body_com_pos_w=torch.zeros((num_envs, nb, 3), dtype=torch.float32),
            body_com_lin_vel_w=torch.zeros((num_envs, nb, 3), dtype=torch.float32),
            body_com_ang_vel_w=torch.zeros((num_envs, nb, 3), dtype=torch.float32),
        )


class TestM2BIsaacAdapter(unittest.TestCase):
    def test_env_origins_and_substep_duplicate_guard(self) -> None:
        robot = _FakeG1Articulation(num_envs=2)
        origins = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.50]], dtype=torch.float32)
        sole = G1SoleGeometry()
        # Both envs have sole submerged 10 mm relative to their own env_origin z
        for e in range(2):
            ankle_z = float(origins[e, 2]) - sole.z_sole - 0.010
            robot.data.body_link_pos_w[e, 1] = torch.tensor([origins[e, 0], 0.1, ankle_z])
            robot.data.body_link_pos_w[e, 2] = torch.tensor([origins[e, 0], -0.1, ankle_z])
            robot.data.body_com_pos_w[e] = robot.data.body_link_pos_w[e].clone()
            robot.data.body_com_lin_vel_w[e, 1:, 2] = -0.20

        cfg = BatchedMudFootConfig(params=TABLE_S1_VERTICAL[25])
        adapter = IsaacG1MudAdapter(robot, cfg, env_origins=origins, enabled=True)
        rec = adapter.step_and_apply(dt=0.005)

        # Identical relative states across different env_origins -> identical mud forces
        self.assertTrue(torch.allclose(rec.wrench_out.F_total_w[0], rec.wrench_out.F_total_w[1], atol=1e-5))
        self.assertGreater(float(rec.wrench_out.F_mud_z[0, 0].item()), 50.0)

        # Duplicate call in same substep must fail
        with self.assertRaises(RuntimeError):
            adapter.step_and_apply(dt=0.005)

        # After notify_sim_stepped(), next substep succeeds
        adapter.notify_sim_stepped()
        rec2 = adapter.step_and_apply(dt=0.005)
        self.assertGreater(float(rec2.wrench_out.F_mud_z[0, 0].item()), 50.0)

    def test_external_disturbance_merge_and_clear_preserves_other_forces(self) -> None:
        robot = _FakeG1Articulation(num_envs=2)
        sole = G1SoleGeometry()
        ankle_z = -sole.z_sole - 0.010
        robot.data.body_link_pos_w[:, 1:, 2] = ankle_z
        robot.data.body_com_pos_w[:, 1:, 2] = ankle_z
        robot.data.body_com_lin_vel_w[:, 1:, 2] = -0.15

        # Pre-existing disturbance on pelvis AND on left foot
        robot._external_force_b[:, 0] = torch.tensor([12.0, -3.0, 0.0])
        robot._external_force_b[:, 1] = torch.tensor([5.0, 0.0, 0.0])
        robot.has_external_wrench = True

        adapter = IsaacG1MudAdapter(robot, BatchedMudFootConfig(params=TABLE_S1_VERTICAL[25]), enabled=True)
        rec = adapter.step_and_apply(dt=0.005)
        self.assertTrue(rec.external_disturbance_detected)
        # Left foot buffer must equal pre-existing [5,0,0] + mud force
        expected_left = torch.tensor([5.0, 0.0, 0.0]) + rec.mud_force_b[0, 0]
        self.assertTrue(torch.allclose(robot._external_force_b[0, 1], expected_left, atol=1e-5))
        # Pelvis untouched
        self.assertTrue(torch.allclose(robot._external_force_b[0, 0], torch.tensor([12.0, -3.0, 0.0]), atol=1e-6))

        # Clearing mud wrench restores exact pre-existing disturbances and keeps has_external_wrench=True
        adapter.clear_mud_wrench()
        self.assertTrue(torch.allclose(robot._external_force_b[0, 1], torch.tensor([5.0, 0.0, 0.0]), atol=1e-5))
        self.assertTrue(torch.allclose(robot._external_force_b[0, 0], torch.tensor([12.0, -3.0, 0.0]), atol=1e-6))
        self.assertTrue(robot.has_external_wrench)

    def test_partial_reset_only_clears_target_env(self) -> None:
        robot = _FakeG1Articulation(num_envs=2)
        sole = G1SoleGeometry()
        ankle_z = -sole.z_sole - 0.012
        robot.data.body_link_pos_w[:, 1:, 2] = ankle_z
        robot.data.body_com_pos_w[:, 1:, 2] = ankle_z
        robot.data.body_com_lin_vel_w[:, 1:, 2] = -0.2

        adapter = IsaacG1MudAdapter(robot, BatchedMudFootConfig(params=TABLE_S1_VERTICAL[25]), enabled=True)
        adapter.step_and_apply(dt=0.005)
        q0 = adapter.model.channels.q[0].clone()
        f0 = robot._external_force_b[0, 1:].clone()

        adapter.reset(env_ids=[1])
        self.assertTrue(torch.equal(adapter.model.channels.q[0], q0))
        self.assertTrue(torch.equal(robot._external_force_b[0, 1:], f0))
        self.assertFalse(bool(adapter.model.channels.in_contact[1].any().item()))
        self.assertEqual(float(robot._external_force_b[1, 1:].abs().max().item()), 0.0)

    def test_robot_reset_before_and_after_adapter_reset_no_ghost_force(self) -> None:
        """Regression for R2 (-106 N ghost force when robot.reset() zeroes buffer before adapter.reset())."""
        robot = _FakeG1Articulation(num_envs=2)
        robot.data.body_link_pos_w[:, :, 2] = 0.024424
        robot.data.body_com_pos_w[:, :, 2] = 0.024424
        adapter = IsaacG1MudAdapter(robot, BatchedMudFootConfig(params=TABLE_S1_VERTICAL[25]), enabled=True)

        # Case 1: notify_sim_stepped() already restored baseline before robot.reset() + adapter.reset()
        adapter.step_and_apply(0.005)
        adapter.notify_sim_stepped()
        self.assertFalse(bool(robot._external_force_b.any().item()))
        robot._external_force_b[1] = 0.0
        robot._external_torque_b[1] = 0.0
        adapter.reset([1])
        self.assertFalse(bool(robot._external_force_b[1].any().item()))
        self.assertFalse(bool(robot._external_torque_b[1].any().item()))

        # Case 2: robot.reset() runs mid-substep BEFORE notify_sim_stepped(), then adapter.reset()
        adapter.step_and_apply(0.005)
        self.assertTrue(bool(robot._external_force_b[1, 1].any().item()))
        robot._external_force_b[1] = 0.0
        robot._external_torque_b[1] = 0.0
        adapter.reset([1])
        self.assertFalse(bool(robot._external_force_b[1].any().item()))
        self.assertFalse(bool(robot._external_torque_b[1].any().item()))
        adapter.notify_sim_stepped()

    def test_uses_external_wrench_positions_rejected(self) -> None:
        robot = _FakeG1Articulation(num_envs=2)
        robot.uses_external_wrench_positions = True
        adapter = IsaacG1MudAdapter(robot, BatchedMudFootConfig(params=TABLE_S1_VERTICAL[25]), enabled=True)
        with self.assertRaises(RuntimeError):
            adapter.step_and_apply(0.005)

    def test_rotated_sole_patch_min_z_calibration(self) -> None:
        import math
        from mud_GPU_env.probe_g1_mud import compute_sole_patch_min_z_rel

        sole = G1SoleGeometry()
        # Pitch toe down by 5 deg -> front patches dip below ankle_z + sole.z_sole
        pitch = math.radians(5.0)
        q_pitch = torch.tensor([math.cos(0.5 * pitch), 0.0, math.sin(0.5 * pitch), 0.0], dtype=torch.float32)
        pos = torch.tensor([[0.0, 0.1, -sole.z_sole], [0.0, -0.1, -sole.z_sole]], dtype=torch.float32)
        quat = torch.stack([q_pitch, torch.tensor([1.0, 0.0, 0.0, 0.0])], dim=0)
        lz, rz, min_both = compute_sole_patch_min_z_rel(pos, quat, sole=sole)
        self.assertAlmostEqual(rz, 0.0, places=6)
        self.assertLess(lz, -0.005)
        self.assertEqual(min_both, lz)

    def test_probe_b_compiles_cleanly(self) -> None:
        py_compile.compile(str(REPO_ROOT / "src/mud_GPU_env/probe_g1_mud.py"), doraise=True)


if __name__ == "__main__":
    unittest.main()
