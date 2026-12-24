"""Local CPU unit tests for M2-A wrench frame transforms, analytic expectations, and guards."""

from __future__ import annotations

import math
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mud_GPU_env.wrench_utils import (
    body_wrench_to_world_frame,
    box_principal_inertia,
    compute_eccentric_torque_w,
    expected_angular_velocity_delta,
    expected_linear_velocity_delta,
    validate_fresh_output_dir,
    world_angular_momentum,
    world_wrench_to_body_frame,
)


class TestM2AWrenchUtils(unittest.TestCase):
    def test_world_body_wrench_roundtrip_and_yaw90(self) -> None:
        s = math.sqrt(0.5)
        q = torch.tensor([[s, 0.0, 0.0, s]], dtype=torch.float64)  # +90 deg yaw
        F_w = torch.tensor([[0.0, 10.0, 5.0]], dtype=torch.float64)  # world +y is body +x
        tau_w = torch.tensor([[-2.0, 0.0, 3.0]], dtype=torch.float64)  # world -x is body +y

        F_b, tau_b = world_wrench_to_body_frame(F_w, tau_w, q)
        self.assertTrue(torch.allclose(F_b, torch.tensor([[10.0, 0.0, 5.0]], dtype=torch.float64), atol=1e-12))
        self.assertTrue(torch.allclose(tau_b, torch.tensor([[0.0, 2.0, 3.0]], dtype=torch.float64), atol=1e-12))

        F_w2, tau_w2 = body_wrench_to_world_frame(F_b, tau_b, q)
        self.assertTrue(torch.allclose(F_w2, F_w, atol=1e-12))
        self.assertTrue(torch.allclose(tau_w2, tau_w, atol=1e-12))

    def test_eccentric_torque_and_angular_momentum_consistency(self) -> None:
        com = torch.tensor([[1.0, 2.0, 0.05]], dtype=torch.float64)
        r_apply = com + torch.tensor([[0.08, 0.0, 0.0]], dtype=torch.float64)
        F_w = torch.tensor([[0.0, 0.0, 20.0]], dtype=torch.float64)
        tau_w = compute_eccentric_torque_w(r_apply, com, F_w)
        self.assertTrue(torch.allclose(tau_w, torch.tensor([[0.0, -1.6, 0.0]], dtype=torch.float64), atol=1e-12))

        I_diag = torch.tensor(box_principal_inertia(2.0, 0.20, 0.10, 0.04), dtype=torch.float64)
        q = torch.tensor([[0.8, 0.2, -0.3, 0.5]], dtype=torch.float64)
        dt = 0.005
        dw_w = expected_angular_velocity_delta(tau_w, q, I_diag, dt)
        L_w = world_angular_momentum(dw_w, q, I_diag)
        # L_w = tau_w * dt must hold in arbitrary 3D orientation
        self.assertTrue(torch.allclose(L_w, tau_w * dt, atol=1e-12))

    def test_linear_velocity_delta(self) -> None:
        g = torch.tensor([0.0, 0.0, -9.81], dtype=torch.float64)
        F = torch.tensor([[0.0, 0.0, 30.0]], dtype=torch.float64)
        dv = expected_linear_velocity_delta(F, mass=2.0, gravity_w=g, dt=0.005)
        self.assertAlmostEqual(float(dv[0, 2].item()), (15.0 - 9.81) * 0.005, places=12)

    def test_fresh_output_dir_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "old.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                validate_fresh_output_dir(p, allow_overwrite=False)
            self.assertEqual(validate_fresh_output_dir(p, allow_overwrite=True), p.resolve())

    def test_probe_a_dt_validation_and_fixed_duration_steps(self) -> None:
        from mud_GPU_env.probe_rigid import compute_free_fall_steps, validate_dt

        self.assertEqual(compute_free_fall_steps(0.005), 40)
        self.assertEqual(compute_free_fall_steps(0.0025), 80)
        self.assertEqual(compute_free_fall_steps(0.00125), 160)
        for bad_dt in (0.0, -0.005, float("nan"), float("inf"), 0.5):
            with self.assertRaises(ValueError):
                validate_dt(bad_dt)

    def test_parent_report_verification_catches_kit_rc0_on_fail_and_stale_json(self) -> None:
        """Regression for R6: SimulationApp.close() returning rc=0 despite passed=False or missing JSON."""
        import json
        from unittest import mock
        from mud_GPU_env import probe_cli

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Worker writes passed=False but exits with rc=0 -> parent MUST fail (rc=1)
            out1 = root / "case_fail_rc0"
            out1.mkdir()

            def _fake_fail_rc0(cmd, check=False):
                (out1 / "probe_a_rigid.json").write_text(json.dumps({"passed": False}), encoding="utf-8")
                return mock.Mock(returncode=0)

            with mock.patch("mud_GPU_env.probe_cli.subprocess.run", side_effect=_fake_fail_rc0):
                rc1 = probe_cli.main(["--stage", "a", "--output-dir", str(out1), "--allow-overwrite"])
            self.assertEqual(rc1, 1)

            # 2. Stale passed=True exists, worker exits rc=0 without writing new JSON -> parent MUST delete stale & fail
            out2 = root / "case_stale"
            out2.mkdir()
            (out2 / "probe_a_rigid.json").write_text(json.dumps({"passed": True}), encoding="utf-8")

            def _fake_no_write_rc0(cmd, check=False):
                return mock.Mock(returncode=0)

            with mock.patch("mud_GPU_env.probe_cli.subprocess.run", side_effect=_fake_no_write_rc0):
                rc2 = probe_cli.main(["--stage", "a", "--output-dir", str(out2), "--allow-overwrite"])
            self.assertEqual(rc2, 1)
            self.assertFalse((out2 / "probe_a_rigid.json").exists())

            # 3. Positive: worker writes fresh passed=True and exits rc=0 -> parent returns 0
            out3 = root / "case_pass"
            out3.mkdir()

            def _fake_pass_rc0(cmd, check=False):
                (out3 / "probe_a_rigid.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
                return mock.Mock(returncode=0)

            with mock.patch("mud_GPU_env.probe_cli.subprocess.run", side_effect=_fake_pass_rc0):
                rc3 = probe_cli.main(["--stage", "a", "--output-dir", str(out3), "--allow-overwrite"])
            self.assertEqual(rc3, 0)

    def test_probe_modules_compile_cleanly(self) -> None:
        for rel in ("src/mud_GPU_env/probe_rigid.py", "src/mud_GPU_env/probe_cli.py"):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)


if __name__ == "__main__":
    unittest.main()
