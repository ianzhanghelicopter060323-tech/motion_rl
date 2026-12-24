"""Local CPU unit tests for M3 Stage 2 closed-loop proxy, metrics, paired comparison, and parent guards."""

from __future__ import annotations

import json
import py_compile
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mud_GPU_env.batched_foot import BatchedDualFootMudModel
from mud_GPU_env.closed_loop_core import (
    MudContactSensorProxy,
    compare_rigid_and_mud_runs,
    compute_episode_metrics,
    compute_foot_center_sinkage,
    partition_m3_fall_body_indices,
)
from mud_GPU_env import compare_eval_runs
from mud_GPU_env.contact_diagnostics import MudContactTimeTracker
from mud_GPU_env.params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL


@dataclass
class _StubSensorData:
    current_contact_time: torch.Tensor
    last_contact_time: torch.Tensor
    current_air_time: torch.Tensor
    last_air_time: torch.Tensor
    net_forces_w: torch.Tensor


class _StubContactSensor:
    def __init__(self, num_envs: int = 1, num_bodies: int = 5):
        self.body_names = ["pelvis", "left_ankle_roll_link", "torso_link", "right_ankle_roll_link", "hand"]
        self.data = _StubSensorData(
            current_contact_time=torch.zeros((num_envs, num_bodies)),
            last_contact_time=torch.zeros((num_envs, num_bodies)),
            current_air_time=torch.zeros((num_envs, num_bodies)),
            last_air_time=torch.zeros((num_envs, num_bodies)),
            net_forces_w=torch.zeros((num_envs, num_bodies, 3)),
        )
        # Put non-zero self-collision reading on non-foot body 2 (torso)
        self.data.current_contact_time[:, 2] = 0.12

    def compute_first_contact(self, dt: float, abs_tol: float = 1e-8) -> torch.Tensor:
        out = torch.zeros_like(self.data.current_contact_time, dtype=torch.bool)
        out[:, 2] = True  # non-foot self-collision event
        return out


def _write_synthetic_run(
    run_dir: Path,
    mode: str,
    *,
    duration_s: float = 0.04,
    step_dt: float = 0.02,
    dt_phys: float = 0.005,
    speed_cmd: float = 1.0,
    valid_substeps: int = 8,
    yaw_rad: float = 0.0,
    drop_json_keys: tuple[str, ...] = (),
    drop_ctrl_keys: tuple[str, ...] = (),
    drop_sub_keys: tuple[str, ...] = (),
    extra_cmd_vy: float = 0.0,
    leak_auto_reset: bool = False,
    nan_field: str | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    decimation = int(round(step_dt / dt_phys))
    full_sub = int(round(duration_s / step_dt)) * decimation
    T_sub = full_sub
    T_ctrl = int(round(duration_s / step_dt))
    E = 1

    valid_sub = np.zeros((T_sub, E), dtype=bool)
    valid_sub[:valid_substeps, 0] = True
    if leak_auto_reset and valid_substeps < T_sub - 1:
        valid_sub[valid_substeps + 1, 0] = True

    valid_ctrl = np.zeros((T_ctrl, E), dtype=bool)
    n_valid_ctrl = max(1, min(T_ctrl, (valid_substeps + decimation - 1) // decimation))
    valid_ctrl[:n_valid_ctrl, 0] = True

    init_pos = np.array([[1.0, 2.0, 0.78]], dtype=np.float64)
    init_quat = np.array([[np.cos(0.5 * yaw_rad), 0.0, 0.0, np.sin(0.5 * yaw_rad)]], dtype=np.float64)
    init_q = np.zeros((E, 12), dtype=np.float64)
    init_qd = np.zeros((E, 12), dtype=np.float64)

    # Move forward along initial heading + small lateral drift along initial lateral axis
    fwd = np.array([np.cos(yaw_rad), np.sin(yaw_rad)])
    lat = np.array([-np.sin(yaw_rad), np.cos(yaw_rad)])
    root_pos = np.zeros((T_sub, E, 3), dtype=np.float64)
    for t in range(T_sub):
        frac = (t + 1) / float(T_sub)
        xy = init_pos[0, :2] + fwd * (1.0 * frac) + lat * (0.20 * frac if mode == "mud" else 0.05 * frac)
        root_pos[t, 0, :2] = xy
        root_pos[t, 0, 2] = 0.78

    vx_val = 0.8 if mode == "mud" else 1.0
    root_lin_vel_b = np.zeros((T_sub, E, 3), dtype=np.float64)
    root_lin_vel_b[:, 0, 0] = vx_val

    foot_torque = np.full((T_sub, E, 2, 3), np.nan if mode == "rigid" else 1.5, dtype=np.float64)
    foot_force = np.zeros((T_sub, E, 2, 3), dtype=np.float64)
    orig_force = np.zeros((T_sub, E, 2, 3), dtype=np.float64)

    sub = {
        "time_s": (np.arange(T_sub, dtype=np.float64) + 1.0) * dt_phys,
        "dt_s": np.full((T_sub,), dt_phys, dtype=np.float64),
        "first_episode_valid": valid_sub,
        "post_fall_tail": np.zeros((T_sub, E), dtype=bool),
        "post_fall_after_auto_reset": np.zeros((T_sub, E), dtype=bool),
        "root_pos_w": root_pos,
        "root_lin_vel_b": root_lin_vel_b,
        "foot_center_sinkage_m": np.full((T_sub, E, 2), 0.012 if mode == "mud" else 0.0),
        "foot_max_sinkage_m": np.full((T_sub, E, 2), 0.018 if mode == "mud" else 0.0),
        "foot_negative_impulse_step_Ns": np.zeros((T_sub, E, 2)),
        "foot_force_w": foot_force,
        "orig_sensor_foot_force_w": orig_force,
        "foot_torque_w": foot_torque,
        "foot_slip_speed_mps": np.full((T_sub, E, 2), 0.12 if mode == "mud" else 0.02),
        "foot_submerged": np.ones((T_sub, E, 2), dtype=bool),
        "foot_positive_support": np.ones((T_sub, E, 2), dtype=bool),
        "foot_suction_only": np.zeros((T_sub, E, 2), dtype=bool),
    }
    if nan_field is not None:
        sub[nan_field][0] = np.nan
    for k in drop_sub_keys:
        sub.pop(k, None)
    np.savez_compressed(run_dir / "substeps.npz", **sub)

    cmd = np.zeros((T_ctrl, E, 3), dtype=np.float32)
    cmd[:, :, 0] = speed_cmd
    cmd[:, :, 1] = extra_cmd_vy
    ctrl = {
        "time_s": (np.arange(T_ctrl, dtype=np.float64) + 1.0) * step_dt,
        "first_episode_valid": valid_ctrl,
        "obs_policy": np.ones((T_ctrl, E, 10), dtype=np.float32) * 0.5,
        "obs_history": np.ones((T_ctrl, E, 20), dtype=np.float32) * 0.25,
        "action": np.ones((T_ctrl, E, 6), dtype=np.float32) * -0.2,
        "command": cmd,
        "init_root_pos_w": init_pos,
        "init_root_quat_wxyz": init_quat,
        "init_joint_pos": init_q,
        "init_joint_vel": init_qd,
    }
    for k in drop_ctrl_keys:
        ctrl.pop(k, None)
    np.savez_compressed(run_dir / "control_steps.npz", **ctrl)

    fallen = valid_substeps < full_sub
    meta = {
        "ok": True,
        "ground_mode": mode,
        "checkpoint_sha256": "deadbeef",
        "actual_physics_dt_s": dt_phys,
        "step_dt_s": step_dt,
        "decimation": decimation,
        "num_envs": E,
        "seed": 42,
        "speed_cmd_mps": speed_cmd,
        "duration_s": duration_s,
        "terrain_removed": True if mode == "mud" else False,
        "disabled_ground_colliders": 0,
        "metrics": {
            "finite": True,
            "fallen_envs": 1 if fallen else 0,
            "fall_times_s": [valid_substeps * dt_phys] if fallen else [],
            "fall_reasons": ["pelvis_too_low"] if fallen else [],
            "foot_torque_measured": mode == "mud",
            "max_foot_torque_norm_Nm": 2.598 if mode == "mud" else None,
        },
    }
    for k in drop_json_keys:
        meta.pop(k, None)
    (run_dir / f"eval_{mode}.json").write_text(json.dumps(meta), encoding="utf-8")


class TestM3ClosedLoopCore(unittest.TestCase):
    def test_contact_sensor_proxy_maps_feet_and_preserves_nonfoot(self) -> None:
        orig = _StubContactSensor(num_envs=1, num_bodies=5)
        tracker = MudContactTimeTracker(num_envs=1, device="cpu", dtype=torch.float32)
        proxy = MudContactSensorProxy(orig, tracker, foot_sensor_ids=[1, 3])

        sole = G1SoleGeometry()
        model = BatchedDualFootMudModel(1, BatchedMudFootConfig(TABLE_S1_VERTICAL[25]), sole=sole, dtype=torch.float32)
        # Left foot submerged 15 mm, right foot airborne
        pos = torch.tensor([[[0.0, 0.1, -sole.z_sole - 0.015], [0.0, -0.1, -sole.z_sole + 0.05]]], dtype=torch.float32)
        quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
        zero = torch.zeros((1, 2, 3), dtype=torch.float32)
        w = model.step(pos, quat, zero, zero, 0.005)
        tracker.update(w, 0.005)

        ct = proxy.data.current_contact_time
        self.assertAlmostEqual(float(ct[0, 1].item()), 0.005, places=6)  # left foot from tracker
        self.assertEqual(float(ct[0, 3].item()), 0.0)                    # right foot airborne
        self.assertAlmostEqual(float(ct[0, 2].item()), 0.12, places=6)   # torso self-collision preserved

        fc = proxy.compute_first_contact(0.005)
        self.assertTrue(bool(fc[0, 1].item()))
        self.assertFalse(bool(fc[0, 3].item()))
        self.assertTrue(bool(fc[0, 2].item()))  # non-foot preserved

    def test_foot_center_sinkage_and_first_episode_isolation(self) -> None:
        sole = G1SoleGeometry()
        pos = torch.tensor([[[0.0, 0.1, -sole.z_sole - 0.012], [0.0, -0.1, -sole.z_sole + 0.02]]], dtype=torch.float64)
        quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]], dtype=torch.float64)
        sink = compute_foot_center_sinkage(pos, quat, sole=sole)
        self.assertAlmostEqual(float(sink[0, 0].item()), 0.012, places=6)
        self.assertEqual(float(sink[0, 1].item()), 0.0)

        # Build synthetic substeps where last 3 steps are post-fall tail with extreme values
        T, E = 10, 1
        valid = np.ones((T, E), dtype=bool)
        tail = np.zeros((T, E), dtype=bool)
        valid[7:, 0] = False
        tail[7:, 0] = True
        vx = np.full((T, E, 3), 1.0, dtype=np.float64)
        vx[7:, 0, 0] = 999.0  # must be ignored by first_episode_valid!
        substeps = {
            "dt_s": np.full((T,), 0.005),
            "first_episode_valid": valid,
            "post_fall_tail": tail,
            "root_lin_vel_b": vx,
            "root_pos_w": np.zeros((T, E, 3)),
            "foot_center_sinkage_m": np.full((T, E, 2), 0.010),
            "foot_max_sinkage_m": np.full((T, E, 2), 0.015),
            "foot_negative_impulse_step_Ns": np.full((T, E, 2), -0.05),
            "foot_torque_w": np.zeros((T, E, 2, 3)),
            "foot_slip_speed_mps": np.full((T, E, 2), 0.02),
            "foot_submerged": np.ones((T, E, 2), dtype=bool),
            "foot_positive_support": np.ones((T, E, 2), dtype=bool),
            "foot_suction_only": np.zeros((T, E, 2), dtype=bool),
        }
        ctrl = {
            "first_episode_valid": np.ones((2, E), dtype=bool),
            "action": np.zeros((2, E, 4)),
            "command": np.full((2, E, 3), 1.0, dtype=np.float32),
        }
        metrics = compute_episode_metrics(
            substeps, ctrl, speed_cmd_mps=1.0, initial_xy=np.zeros((1, 2)),
            fall_info={"fallen_envs": 1, "fallen_mask": [True], "fall_times_s": [0.035], "fall_reasons": ["pelvis_too_low"]},
            ground_mode="rigid",
            expected_full_substeps=10,
        )
        self.assertTrue(metrics["finite"])
        self.assertTrue(metrics["command_match_ok"])
        self.assertTrue(metrics["full_steps_ok"])
        self.assertFalse(metrics["foot_torque_measured"])
        self.assertIsNone(metrics["max_foot_torque_norm_Nm"])
        self.assertAlmostEqual(metrics["vx_rmse_body_mps"], 0.0, places=6)
        self.assertEqual(metrics["post_fall_tail_substeps_total"], 3)
        self.assertEqual(metrics["fallen_envs"], 1)

    def test_compare_rigid_and_mud_rejects_speed_or_duration_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            r_dir, m_dir = root / "r", root / "m"
            _write_synthetic_run(r_dir, "rigid", duration_s=0.04, valid_substeps=8)
            _write_synthetic_run(m_dir, "mud", duration_s=0.06, valid_substeps=12)
            paired = compare_rigid_and_mud_runs(r_dir, m_dir)
            self.assertFalse(paired["ok"])
            self.assertFalse(paired["paired_checks"]["duration_match"])

    def test_compare_rigid_and_mud_strict_missing_fields_and_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Missing required init_root_pos_w / obs_history / command / duration_s -> FAIL + CLI rc=1
            for case_name, kwargs in [
                ("drop_init", {"drop_ctrl_keys": ("init_root_pos_w",)}),
                ("drop_hist", {"drop_ctrl_keys": ("obs_history",)}),
                ("drop_cmd", {"drop_ctrl_keys": ("command",)}),
                ("drop_dur", {"drop_json_keys": ("duration_s",)}),
                ("bad_vy", {"extra_cmd_vy": 0.15}),
                ("auto_reset_leak", {"valid_substeps": 4, "leak_auto_reset": True}),
                ("nan_mud_torque", {"nan_field": "foot_torque_w"}),
            ]:
                r_dir = root / f"r_{case_name}"
                m_dir = root / f"m_{case_name}"
                out_json = root / f"out_{case_name}.json"
                _write_synthetic_run(r_dir, "rigid")
                _write_synthetic_run(m_dir, "mud", **kwargs)
                rc = compare_eval_runs.main(["--rigid-dir", str(r_dir), "--mud-dir", str(m_dir), "--output", str(out_json)])
                self.assertEqual(rc, 1, msg=f"case {case_name} must return 1")
                rep = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertFalse(rep["ok"], msg=f"case {case_name} must have ok=False")

            # 2. NaN in rigid foot_force_w must fail even though rigid foot_torque_w NaN is allowed
            r_bad, m_ok = root / "r_nan_f", root / "m_nan_f"
            _write_synthetic_run(r_bad, "rigid", nan_field="foot_force_w")
            _write_synthetic_run(m_ok, "mud")
            rep_nan = compare_rigid_and_mud_runs(r_bad, m_ok)
            self.assertFalse(rep_nan["ok"])

    def test_compare_rigid_and_mud_and_parent_fail_guard(self) -> None:
        from mud_GPU_env import eval_g1_mud

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            r_dir = root / "rigid"
            m_dir = root / "mud"
            # Early stop on mud (4/8 substeps) with +90 deg initial yaw
            _write_synthetic_run(r_dir, "rigid", valid_substeps=8, yaw_rad=0.5 * np.pi)
            _write_synthetic_run(m_dir, "mud", valid_substeps=4, yaw_rad=0.5 * np.pi)

            out_cmp = root / "cmp.json"
            rc_cli = compare_eval_runs.main(["--rigid-dir", str(r_dir), "--mud-dir", str(m_dir), "--output", str(out_cmp)])
            self.assertEqual(rc_cli, 0)
            paired = json.loads(out_cmp.read_text(encoding="utf-8"))
            self.assertTrue(paired["ok"])
            self.assertEqual(paired["paired_checks"]["first_obs_max_abs_diff"], 0.0)
            self.assertEqual(paired["paired_checks"]["first_action_max_abs_diff"], 0.0)
            self.assertEqual(paired["common_valid_window"]["common_valid_substeps_per_env"], [4])
            # Common window (steps 0..3 -> frac 1/8..4/8=0.5): rigid lat=0.05*0.5=0.025, mud lat=0.20*0.5=0.10
            self.assertAlmostEqual(paired["common_valid_window"]["rigid"]["max_lateral_drift_m"], 0.025, places=6)
            self.assertAlmostEqual(paired["common_valid_window"]["mud"]["max_lateral_drift_m"], 0.10, places=6)
            self.assertAlmostEqual(paired["common_valid_window"]["mud"]["vx_rmse_body_mps"], 0.2, places=6)
            self.assertAlmostEqual(paired["common_valid_window"]["mud"]["mean_positive_support_slip_mps"], 0.12, places=6)
            # eval_g1_mud --compare-only works offline without --checkpoint
            rc_script_cmp = eval_g1_mud.main([
                "--compare-only", "--rigid-dir", str(r_dir), "--mud-dir", str(m_dir), "--output-dir", str(root / "cmp_dir")
            ])
            self.assertEqual(rc_script_cmp, 0)

            # Parent guard: worker writes ok=False (e.g. NaN) but Kit returns rc=0 -> parent MUST return 1
            bad_out = root / "bad_run"
            ckpt = root / "fake.pt"
            ckpt.write_bytes(b"pt")

            def _fake_nan_rc0(cmd, check=False):
                bad_out.mkdir(parents=True, exist_ok=True)
                (bad_out / "eval_mud.json").write_text(json.dumps({"ok": False, "metrics": {"finite": False}}), encoding="utf-8")
                return mock.Mock(returncode=0)

            with mock.patch("mud_GPU_env.eval_g1_mud.subprocess.run", side_effect=_fake_nan_rc0):
                rc = eval_g1_mud.main([
                    "--checkpoint", str(ckpt),
                    "--output-dir", str(bad_out),
                    "--mode", "mud",
                ])
            self.assertEqual(rc, 1)

    def test_m3_ankle_foot_partition_and_legacy_flag(self) -> None:
        bodies = [
            "pelvis", "torso_link", "left_knee_link", "right_knee_link",
            "left_ankle_pitch_link", "right_ankle_pitch_link",
            "left_ankle_roll_link", "right_ankle_roll_link",
        ]
        p_default = partition_m3_fall_body_indices(bodies, include_ankle_pitch_in_nonfoot_fall=False)
        self.assertEqual(
            set(p_default["excluded_body_names"]),
            {"left_ankle_pitch_link", "right_ankle_pitch_link", "left_ankle_roll_link", "right_ankle_roll_link"},
        )
        self.assertNotIn("right_ankle_pitch_link", p_default["non_foot_body_names"])
        self.assertIn("right_knee_link", p_default["non_foot_body_names"])

        p_legacy = partition_m3_fall_body_indices(bodies, include_ankle_pitch_in_nonfoot_fall=True)
        self.assertIn("right_ankle_pitch_link", p_legacy["non_foot_body_names"])
        self.assertIn("left_ankle_pitch_link", p_legacy["non_foot_body_names"])

    def test_lateral_drift_projects_onto_initial_heading_90deg_yaw(self) -> None:
        T, E = 5, 2
        # Env 0: yaw0 = +90 deg (+pi/2, facing world +Y); moves +2.0 m along +Y and -0.15 m along -X
        # Env 1: yaw0 = -90 deg (-pi/2, facing world -Y); moves -3.0 m along -Y and +0.25 m along +X
        s = float(np.sqrt(0.5))
        init_quat = np.array([[s, 0.0, 0.0, s], [s, 0.0, 0.0, -s]], dtype=np.float64)
        init_xy = np.array([[1.0, 2.0], [-1.0, 0.5]], dtype=np.float64)
        root_pos = np.zeros((T, E, 3), dtype=np.float64)
        for t in range(T):
            frac = t / float(T - 1)
            root_pos[t, 0, 0] = init_xy[0, 0] - 0.15 * frac
            root_pos[t, 0, 1] = init_xy[0, 1] + 2.00 * frac
            root_pos[t, 1, 0] = init_xy[1, 0] + 0.25 * frac
            root_pos[t, 1, 1] = init_xy[1, 1] - 3.00 * frac

        substeps = {
            "dt_s": np.full((T,), 0.005),
            "first_episode_valid": np.ones((T, E), dtype=bool),
            "post_fall_tail": np.zeros((T, E), dtype=bool),
            "root_lin_vel_b": np.full((T, E, 3), 1.0, dtype=np.float64),
            "root_pos_w": root_pos,
            "foot_center_sinkage_m": np.zeros((T, E, 2)),
            "foot_max_sinkage_m": np.zeros((T, E, 2)),
            "foot_negative_impulse_step_Ns": np.zeros((T, E, 2)),
            "foot_torque_w": np.zeros((T, E, 2, 3)),
            "foot_slip_speed_mps": np.zeros((T, E, 2)),
            "foot_submerged": np.ones((T, E, 2), dtype=bool),
            "foot_positive_support": np.ones((T, E, 2), dtype=bool),
            "foot_suction_only": np.zeros((T, E, 2), dtype=bool),
        }
        ctrl = {
            "first_episode_valid": np.ones((1, E), dtype=bool),
            "action": np.zeros((1, E, 4)),
            "command": np.full((1, E, 3), 1.0, dtype=np.float32),
            "init_root_quat_wxyz": init_quat,
        }
        metrics = compute_episode_metrics(
            substeps, ctrl, speed_cmd_mps=1.0, initial_xy=init_xy,
            fall_info={"fallen_envs": 0, "fallen_mask": [False, False], "fall_times_s": [], "fall_reasons": []},
            ground_mode="mud",
            expected_full_substeps=T,
        )
        # Must measure 0.25 m lateral drift, NOT 2.0 m / 3.0 m world-Y forward travel!
        self.assertAlmostEqual(metrics["max_lateral_drift_m"], 0.25, places=6)

        # Pure forward travel at +90 deg yaw must have 0.0 lateral drift
        root_pos_pure = np.zeros((T, 1, 3), dtype=np.float64)
        root_pos_pure[:, 0, 0] = init_xy[0, 0]
        root_pos_pure[:, 0, 1] = init_xy[0, 1] + np.linspace(0.0, 2.0, T)
        sub_pure = {k: (v[:, :1] if v.ndim >= 2 else v) for k, v in substeps.items()}
        sub_pure["root_pos_w"] = root_pos_pure
        ctrl_pure = {
            "first_episode_valid": np.ones((1, 1), dtype=bool),
            "action": np.zeros((1, 1, 4)),
            "command": np.full((1, 1, 3), 1.0, dtype=np.float32),
            "init_root_quat_wxyz": init_quat[:1],
        }
        m_pure = compute_episode_metrics(
            sub_pure, ctrl_pure, speed_cmd_mps=1.0, initial_xy=init_xy[:1],
            fall_info={"fallen_envs": 0, "fallen_mask": [False], "fall_times_s": [], "fall_reasons": []},
            ground_mode="mud",
            expected_full_substeps=T,
        )
        self.assertAlmostEqual(m_pure["max_lateral_drift_m"], 0.0, places=6)

    def test_eval_g1_mud_compiles_cleanly(self) -> None:
        py_compile.compile(str(REPO_ROOT / "src/mud_GPU_env/eval_g1_mud.py"), doraise=True)
        py_compile.compile(str(REPO_ROOT / "src/mud_GPU_env/compare_eval_runs.py"), doraise=True)


if __name__ == "__main__":
    unittest.main()
