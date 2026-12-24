"""Unit tests for M1 batched PyTorch mud models (Line A D4-A & Line B E4 4x2)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mud_GPU_env.batched_d4a import BatchedScalarMudChannel
from mud_GPU_env.batched_foot import BatchedDualFootMudModel, quat_wxyz_to_rotmat
from mud_GPU_env.params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL
from mud_GPU_env.parity_suite import check_hot_path_purity, run_line_a_parity, run_line_b_parity


class TestM1BatchedMudModel(unittest.TestCase):
    def setUp(self) -> None:
        dev_str = os.environ.get("M1_TEST_DEVICE", "cpu")
        dtype_str = os.environ.get("M1_TEST_DTYPE", "float64")
        if dev_str.startswith("cuda") and not torch.cuda.is_available():
            self.skipTest(f"Requested CUDA device {dev_str} not available")
        self.device = torch.device(dev_str)
        self.dtype = torch.float64 if dtype_str == "float64" else torch.float32

    def test_hot_path_purity_no_loops_no_host_transfers(self) -> None:
        res = check_hot_path_purity()
        self.assertTrue(res["passed"], f"Hot path violations: {res}")

    def test_quat_wxyz_to_rotmat_orthonormal_and_yaw90(self) -> None:
        # 90 deg yaw about +z: w=cos(pi/4), z=sin(pi/4)
        s = (0.5) ** 0.5
        q = torch.tensor([[s, 0.0, 0.0, s]], device=self.device, dtype=self.dtype)
        R = quat_wxyz_to_rotmat(q)[0]
        eye = torch.eye(3, device=self.device, dtype=self.dtype)
        self.assertTrue(torch.allclose(R.T @ R, eye, atol=1e-6))
        # +x maps to +y
        v_x = torch.tensor([1.0, 0.0, 0.0], device=self.device, dtype=self.dtype)
        v_rot = R @ v_x
        self.assertTrue(torch.allclose(v_rot, torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=self.dtype), atol=1e-6))

    def test_line_a_exact_vertical_d4a_parity(self) -> None:
        res = run_line_a_parity(device=self.device, dtype=self.dtype, water_contents=(25, 35, 45), dt=0.005)
        self.assertTrue(res["passed"], f"Line A failed: {res}")

    def test_line_b_zoned_foot_e4_parity(self) -> None:
        res = run_line_b_parity(device=self.device, dtype=self.dtype, water_content=25, dt=0.005)
        self.assertTrue(res["passed"], f"Line B failed: {res}")

    def test_airborne_zero_force_and_no_hidden_support(self) -> None:
        cfg = BatchedMudFootConfig(params=TABLE_S1_VERTICAL[25])
        model = BatchedDualFootMudModel(num_envs=2, cfg=cfg, sole=G1SoleGeometry(), device=self.device, dtype=self.dtype)
        # Foot well above z=0 (ankle at z=0.20, sole at z=0.165576 > 0)
        pos = torch.tensor([[[0.0, 0.1, 0.20], [0.0, -0.1, 0.20]]] * 2, device=self.device, dtype=self.dtype)
        quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]] * 2, device=self.device, dtype=self.dtype)
        linv = torch.tensor([[[0.5, 0.1, -0.3], [0.5, -0.1, -0.3]]] * 2, device=self.device, dtype=self.dtype)
        angv = torch.zeros_like(linv)
        out = model.step(pos, quat, linv, angv, dt=0.005)
        self.assertEqual(float(torch.max(torch.abs(out.F_total_w)).item()), 0.0)
        self.assertEqual(float(torch.max(torch.abs(out.tau_total_w)).item()), 0.0)
        self.assertEqual(float(torch.max(torch.abs(out.submerged_area_m2)).item()), 0.0)

    def test_suction_disabled_switch_clears_suction(self) -> None:
        cfg = BatchedMudFootConfig(params=TABLE_S1_VERTICAL[25], suction_enabled=False)
        model = BatchedDualFootMudModel(num_envs=1, cfg=cfg, sole=G1SoleGeometry(), device=self.device, dtype=self.dtype)
        quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], device=self.device, dtype=self.dtype)
        angv = torch.zeros((1, 2, 3), device=self.device, dtype=self.dtype)
        # Push into mud, then retract while submerged
        for z_ankle, vz in ((0.020, -0.2), (0.015, -0.2), (0.018, 0.3), (0.022, 0.3)):
            pos = torch.tensor([[[0.0, 0.1, z_ankle], [0.0, -0.1, z_ankle]]], device=self.device, dtype=self.dtype)
            linv = torch.tensor([[[0.0, 0.0, vz], [0.0, 0.0, vz]]], device=self.device, dtype=self.dtype)
            out = model.step(pos, quat, linv, angv, dt=0.005)
            self.assertEqual(float(torch.max(torch.abs(out.F_suction_z)).item()), 0.0)
            self.assertEqual(float(torch.max(torch.abs(model.channels.s)).item()), 0.0)
            self.assertFalse(bool(model.channels.suction_active.any().item()))

    def test_partial_reset_bool_mask_and_index_list(self) -> None:
        ch = BatchedScalarMudChannel((3, 2, 8), TABLE_S1_VERTICAL[25], device=self.device, dtype=self.dtype)
        d0 = torch.full((3, 2, 8), 0.005, device=self.device, dtype=self.dtype)
        d1 = torch.full((3, 2, 8), 0.010, device=self.device, dtype=self.dtype)
        u = torch.full((3, 2, 8), 0.2, device=self.device, dtype=self.dtype)
        ch.step(d0, u, d1, u, 0.005)
        self.assertTrue(bool(ch.in_contact.all().item()))

        mask = torch.tensor([True, False, True], device=self.device, dtype=torch.bool)
        q_env1_before = ch.q[1].clone()
        ch.reset(mask)
        self.assertFalse(bool(ch.in_contact[0].any().item()))
        self.assertTrue(bool(ch.in_contact[1].all().item()))
        self.assertFalse(bool(ch.in_contact[2].any().item()))
        self.assertTrue(torch.equal(ch.q[1], q_env1_before))


if __name__ == "__main__":
    unittest.main()
