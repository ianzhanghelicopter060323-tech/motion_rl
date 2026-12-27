"""Unit tests for M3.9 local variable-dt event extraction and Isaac online WB math helpers."""

from __future__ import annotations

import unittest
import numpy as np
import torch

from mud_GPU_env.batched_foot import BatchedDualFootMudModel
from mud_GPU_env.m39_isaac_closed_loop import (
    assemble_foot_wrenches_torch,
    build_patch_vertical_jacobian_torch,
    build_sole_local_points_torch,
    compute_tangential_patch_forces_torch,
)
from mud_GPU_env.params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL, UnresolvedAssumptions
from mud_GPU_env.m39_isaac_force_verify import compute_linear_response_prediction
from mud_GPU_env.m39_local_cpu import (
    analyze_closed_loop_events_var_dt,
    extract_mud_cycle_events_var_dt,
)


class TestM39Helpers(unittest.TestCase):
    def test_patch_vertical_jacobian_exact_kinematics(self) -> None:
        """Verify (J_z @ v)_p == v_com_z + (omega x r_arm)_z for arbitrary random kinematics."""
        torch.manual_seed(0)
        nv = 18
        J_feet = torch.randn(2, 6, nv, dtype=torch.float64)
        arms = torch.randn(2, 8, 3, dtype=torch.float64)
        v = torch.randn(nv, dtype=torch.float64)

        Jz = build_patch_vertical_jacobian_torch(J_feet, arms)
        vz_jac = Jz @ v  # (16,)

        vz_direct_list = []
        for fi in range(2):
            v6 = J_feet[fi] @ v
            v_com = v6[:3]
            omega = v6[3:6]
            v_p = v_com[None, :] + torch.linalg.cross(omega[None, :].expand(8, 3), arms[fi], dim=-1)
            vz_direct_list.append(v_p[:, 2])
        vz_direct = torch.cat(vz_direct_list, dim=0)
        self.assertLess(float(torch.max(torch.abs(vz_jac - vz_direct)).item()), 1e-13)

    def test_assemble_foot_wrenches_conservation(self) -> None:
        f_xy = torch.zeros(16, 2, dtype=torch.float64)
        f_z = torch.ones(16, dtype=torch.float64) * 10.0
        arms = torch.zeros(2, 8, 3, dtype=torch.float64)
        arms[0, :, 0] = 0.05  # +x lever arm -> r x F = (0.05, 0, 0) x (0, 0, 10) = (0, -0.5, 0) per patch
        F_tot, tau_tot = assemble_foot_wrenches_torch(f_xy, f_z, arms)
        self.assertAlmostEqual(float(F_tot[0, 2].item()), 80.0, places=12)
        self.assertAlmostEqual(float(tau_tot[0, 1].item()), -4.0, places=12)
        self.assertAlmostEqual(float(tau_tot[1, 1].item()), 0.0, places=12)

    def test_linear_response_prediction_spd(self) -> None:
        nv = 10
        A = torch.randn(nv, nv, dtype=torch.float64)
        M = A.T @ A + torch.eye(nv, dtype=torch.float64)
        J = torch.randn(6, nv, dtype=torch.float64)
        w = torch.randn(6, dtype=torch.float64)
        kd = torch.full((nv,), 5.0, dtype=torch.float64)
        out = compute_linear_response_prediction(M, J, w, dt=1e-3, kd_diag=kd)
        self.assertEqual(tuple(out["dv_bare"].shape), (nv,))
        self.assertEqual(tuple(out["dfoot_with_kd"].shape), (6,))
        # Verify M * dv_bare == dt * J^T w
        res = M @ out["dv_bare"] - 1e-3 * (J.T @ w)
        self.assertLess(float(torch.linalg.norm(res).item()), 1e-13)

    def test_var_dt_cycle_events_exact_impulse(self) -> None:
        """Verify variable-dt cycle extractor integrates impulse with per-step dt_s."""
        dt_s = np.array([0.001, 0.002, 0.001, 0.005, 0.005, 0.001, 0.001], dtype=np.float64)
        t_start = np.concatenate([[0.0], np.cumsum(dt_s[:-1])])
        fz = np.array([100.0, 200.0, -50.0, 0.0, 0.0, 120.0, 80.0], dtype=np.float64)
        sink = np.array([[0.01, 0.01], [0.02, 0.02], [0.005, 0.005], [0.0, 0.0], [0.0, 0.0], [0.01, 0.01], [0.01, 0.01]])
        root = np.zeros((len(dt_s), 3), dtype=np.float64)
        root[:, 2] = 0.70
        trace = {
            "t_start_s": t_start,
            "dt_s": dt_s,
            "F_mud_z_total_N": fz,
            "foot_max_sinkage_m": sink,
            "root_pos_w": root,
            "max_q_thix": np.array([10.0, 10.0, 5.0, 0.0, 0.0, 8.0, 8.0]),
            "max_s_suction": np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0]),
            "min_xi": np.array([0.8, 0.7, 0.9, 1.0, 1.0, 0.85, 0.85]),
        }
        ev = extract_mud_cycle_events_var_dt(trace, min_airborne_s=0.005)
        self.assertFalse(ev["fall_detected"])
        self.assertEqual(ev["valid_complete_cycles"], 1)
        self.assertTrue(ev["all_airborne_zero_force"])
        self.assertTrue(ev["all_history_released"])
        self.assertTrue(ev["last_reentry_load_recovered"])
        c0 = ev["cycles"][0]
        # Exact pos impulse = 100*0.001 + 200*0.002 = 0.50 Ns; neg impulse = -50*0.001 = -0.05 Ns
        self.assertAlmostEqual(c0["pos_impulse_Ns"], 0.50, places=12)
        self.assertAlmostEqual(c0["neg_impulse_Ns"], -0.05, places=12)

    def test_closed_loop_events_var_dt(self) -> None:
        dt_s = np.full(50, 0.002, dtype=np.float64)
        t_start = np.arange(50, dtype=np.float64) * 0.002
        sink = np.zeros((50, 2), dtype=np.float64)
        sink[5:25, 0] = 0.015
        sink[20:45, 1] = 0.012
        fz = np.where((sink[:, 0] > 0) | (sink[:, 1] > 0), 300.0, 0.0)
        root = np.zeros((50, 3), dtype=np.float64)
        root[:, 2] = 0.72
        ev = analyze_closed_loop_events_var_dt(
            {"t_start_s": t_start, "dt_s": dt_s, "F_mud_z_total_N": fz, "foot_max_sinkage_m": sink, "root_pos_w": root}
        )
        self.assertTrue(ev["event_passed"])
        self.assertFalse(ev["fall_detected"])
        self.assertEqual(ev["per_foot"]["left"]["n_touchdowns"], 1)
        self.assertEqual(ev["per_foot"]["right"]["n_touchdowns"], 1)

    def test_tangential_patch_forces_parity_with_batched_foot(self) -> None:
        """Verify compute_tangential_patch_forces_torch matches BatchedDualFootMudModel bit-for-bit."""
        cfg = BatchedMudFootConfig(
            params=TABLE_S1_VERTICAL[25],
            assumptions=UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02),
            use_viscous_implicit_06kg=False,
            tangential_control_enabled=True,
        )
        sole = G1SoleGeometry()
        model = BatchedDualFootMudModel(num_envs=1, cfg=cfg, sole=sole, device="cpu", dtype=torch.float64)
        pts, dA = build_sole_local_points_torch(sole, nx=4, ny=2, device=torch.device("cpu"), dtype=torch.float64)
        self.assertAlmostEqual(dA, model.patch_area, places=15)

        # Place feet submerged at z = 0.01 (sole at -0.0244 m -> depth ~24.4 mm) with horizontal + downward velocity
        foot_pos = torch.tensor([[[0.0, 0.1, 0.01], [0.0, -0.1, 0.005]]], dtype=torch.float64)
        foot_quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=torch.float64)
        foot_linv = torch.tensor([[[0.4, -0.2, -0.15], [-0.3, 0.25, -0.08]]], dtype=torch.float64)
        foot_angv = torch.zeros((1, 2, 3), dtype=torch.float64)
        wout = model.step(foot_pos, foot_quat, foot_linv, foot_angv, dt=0.000625)

        # Recompute patch depths, velocities, and normal forces
        d_m = torch.cat([
            torch.full((8,), 0.0 - (0.01 + sole.z_sole), dtype=torch.float64),
            torch.full((8,), 0.0 - (0.005 + sole.z_sole), dtype=torch.float64),
        ])
        v_xy = torch.cat([
            foot_linv[0, 0, :2].expand(8, 2),
            foot_linv[0, 1, :2].expand(8, 2),
        ], dim=0)
        # Uniform per-patch normal force since ang_vel == 0 & level quat
        f_n = torch.cat([
            torch.full((8,), float(wout.F_mud_z[0, 0].item()) / 8.0, dtype=torch.float64),
            torch.full((8,), float(wout.F_mud_z[0, 1].item()) / 8.0, dtype=torch.float64),
        ])
        f_xy = compute_tangential_patch_forces_torch(v_xy, d_m, f_n, dA, cfg)
        fx_L = float(f_xy[:8, 0].sum().item())
        fy_L = float(f_xy[:8, 1].sum().item())
        fx_R = float(f_xy[8:, 0].sum().item())
        fy_R = float(f_xy[8:, 1].sum().item())
        self.assertAlmostEqual(fx_L, float(wout.F_total_w[0, 0, 0].item()), places=11)
        self.assertAlmostEqual(fy_L, float(wout.F_total_w[0, 0, 1].item()), places=11)
        self.assertAlmostEqual(fx_R, float(wout.F_total_w[0, 1, 0].item()), places=11)
        self.assertAlmostEqual(fy_R, float(wout.F_total_w[0, 1, 1].item()), places=11)


if __name__ == "__main__":
    unittest.main()
