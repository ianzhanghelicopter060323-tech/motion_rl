"""Offline unit tests for E3a Isaac Lab substep collector & validator (no Isaac Sim required)."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from collect_g1_loads import (
    SubstepForceCollector,
    compute_mass_weighted_com,
    parse_args,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    resolve_body_and_sensor_indices,
)
from validate_g1_loads import validate_dataset


class MockEnv:
    """Minimal mock of IsaacLab ManagerBasedRLEnv with mismatched sensor vs robot body orders."""

    def __init__(self, num_envs=2, decimation=4, physics_dt=0.005):
        self.num_envs = num_envs
        self.physics_dt = physics_dt
        self.step_dt = physics_dt * decimation
        self.cfg = SimpleNamespace(decimation=decimation, sim=SimpleNamespace(dt=physics_dt))

        # Deliberately different body ordering between robot and contact sensor!
        self.robot_body_names = ["pelvis", "left_ankle_roll_link", "torso", "right_ankle_roll_link"]
        self.sensor_body_names = ["torso", "right_ankle_roll_link", "pelvis", "left_ankle_roll_link"]
        self.joint_names = ["j0", "j1", "j2"]

        masses = np.tile(np.array([15.0, 2.0, 13.0, 2.0]), (num_envs, 1))
        self.total_mass = 32.0
        self.t = 0.0
        self.vz = 0.0
        self.z = 0.8
        self.reset_called = False

        self.robot = SimpleNamespace(
            body_names=self.robot_body_names,
            joint_names=self.joint_names,
            data=SimpleNamespace(
                default_mass=masses,
                body_com_pos_w=np.zeros((num_envs, 4, 3)),
                body_com_lin_vel_w=np.zeros((num_envs, 4, 3)),
                body_link_pos_w=np.zeros((num_envs, 4, 3)),
                body_link_quat_w=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (num_envs, 4, 1)),
                body_link_lin_vel_w=np.zeros((num_envs, 4, 3)),
                body_link_ang_vel_w=np.zeros((num_envs, 4, 3)),
                root_pos_w=np.zeros((num_envs, 3)),
                root_quat_w=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (num_envs, 1)),
                root_lin_vel_w=np.zeros((num_envs, 3)),
                root_ang_vel_w=np.zeros((num_envs, 3)),
                joint_pos=np.zeros((num_envs, 3), dtype=np.float32),
                joint_vel=np.zeros((num_envs, 3), dtype=np.float32),
            ),
        )
        self.sensor = SimpleNamespace(
            body_names=self.sensor_body_names,
            cfg=SimpleNamespace(update_period=0.0),
            data=SimpleNamespace(net_forces_w=np.zeros((num_envs, 4, 3))),
        )
        self.scene = SimpleNamespace(
            sensors={"contact_forces": self.sensor},
            update=self._scene_update,
        )
        # Allow scene["robot"] indexing
        self.scene = _MockScene(self.robot, self.sensor, self._scene_update)

    def _scene_update(self, dt: float):
        # Simulate non-constant time-varying force with semi-implicit Euler matching PhysX substep impulse:
        # v_t = v_{t-1} + (F_t / M - g) * dt
        if dt <= 0.0:
            return
        self.t += dt
        g = 9.81
        F_tot_z = self.total_mass * (g + 4.0 * math.sin(2.0 * math.pi * 2.5 * self.t))
        a_z = F_tot_z / self.total_mass - g
        self.vz += a_z * dt
        self.z += self.vz * dt

        self.robot.data.body_com_pos_w[:, :, 2] = self.z
        self.robot.data.body_com_lin_vel_w[:, :, 2] = self.vz
        self.robot.data.root_pos_w[:, 2] = self.z
        self.robot.data.root_lin_vel_w[:, 2] = self.vz

        # Put 60% of force on left_ankle_roll_link (sensor idx 3), 40% on right_ankle_roll_link (sensor idx 1)
        self.sensor.data.net_forces_w[:] = 0.0
        self.sensor.data.net_forces_w[:, 3, 2] = 0.6 * F_tot_z
        self.sensor.data.net_forces_w[:, 1, 2] = 0.4 * F_tot_z

    def simulate_control_step(self, trigger_reset_after=False):
        for _ in range(self.cfg.decimation):
            self.scene.update(self.physics_dt)
        if trigger_reset_after:
            # Simulate _reset_idx() INSIDE env.step() BEFORE end_control_step() calling scene.update(0.0)
            # with mutated force buffers (does not advance physics time for non-reset env 0).
            self.reset_called = True
            self.sensor.data.net_forces_w[:] = 99999.0
            self.scene.update(0.0)


class _MockScene:
    def __init__(self, robot, sensor, update_fn):
        self._robot = robot
        self.sensors = {"contact_forces": sensor}
        self.update = update_fn

    def __getitem__(self, key):
        if key == "robot":
            return self._robot
        raise KeyError(key)


def test_body_and_sensor_index_separation():
    idx = resolve_body_and_sensor_indices(
        ["pelvis", "left_ankle_roll_link", "torso", "right_ankle_roll_link"],
        ["torso", "right_ankle_roll_link", "pelvis", "left_ankle_roll_link"],
    )
    assert idx["foot_body_ids"] == [1, 3]
    assert idx["foot_sensor_ids"] == [3, 1]
    assert idx["other_sensor_ids"] == [0, 2]


def test_quat_convention_roundtrip():
    q_xyzw = np.array([0.1, 0.2, 0.3, 0.92736185])
    q_wxyz = quat_xyzw_to_wxyz(q_xyzw)
    assert math.isclose(q_wxyz[0], q_xyzw[3])
    assert np.allclose(quat_wxyz_to_xyzw(q_wxyz), q_xyzw)


def test_mass_weighted_com_independent_of_root():
    masses = np.array([[10.0, 30.0]])
    pos = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    vel = np.array([[[0.0, 0.0, 2.0], [0.0, 0.0, -2.0]]])
    cpos, cvel, mtot = compute_mass_weighted_com(masses, pos, vel)
    assert math.isclose(mtot[0], 40.0)
    assert math.isclose(cpos[0, 2], 0.75)
    assert math.isclose(cvel[0, 2], -1.0)


def test_substep_collector_reset_isolation_and_newton_validation(tmp_path: Path):
    env = MockEnv(num_envs=2, decimation=4, physics_dt=0.005)
    col = SubstepForceCollector(env)
    col.install()

    active = np.array([True, True])
    for step in range(5):
        col.begin_control_step(step, np.zeros((2, 3), dtype=np.float32), np.array([[0.5, 0.0, 0.0]] * 2, dtype=np.float32))
        # Simulate env 1 falling at step 3
        term = np.array([False, step == 3])
        tout = np.array([False, False])
        env.simulate_control_step(trigger_reset_after=(step == 3))
        n_cap = col.end_control_step(active, term, tout)
        assert n_cap == 4
        # Call scene.update(0.0) AFTER end_control_step (simulating _reset_idx buffer refresh): must NOT be recorded!
        env.scene.update(0.0)
        active = active & ~term

    col.uninstall()
    arrays = col.stack_arrays()
    assert arrays["time_s"].shape[0] == 20  # 5 control steps * 4 substeps; reset update ignored
    assert np.max(arrays["foot_forces_w"]) < 1000.0  # no 99999 reset pollution
    # Check sensor mapping: left force is 60%, right is 40%
    ratio = arrays["foot_forces_w"][0, 0, 0, 2] / arrays["foot_forces_w"][0, 0, 1, 2]
    assert math.isclose(ratio, 1.5, rel_tol=1e-9)

    npz_p = tmp_path / "mock.npz"
    meta_p = tmp_path / "mock_meta.json"
    np.savez_compressed(npz_p, **arrays)
    meta_p.write_text(json.dumps({
        "physics_dt_s": 0.005,
        "sensor_update_period_s": 0.0,
        "gravity_mps2": [0.0, 0.0, -9.81],
    }), encoding="utf-8")

    rep = validate_dataset(npz_p, meta_p)
    assert rep["passed"], rep
    # Non-constant force with semi-implicit Euler -> backward-diff Newton residual is near machine precision
    assert rep["stats"]["newton_z_bwd_residual_rms_N"] < 1e-6
    assert rep["stats"]["newton_z_central_residual_rms_N"] is not None
    assert rep["stats"]["valid_substeps_per_env"] == [20, 16]


def test_decimation_under_capture_raises():
    env = MockEnv(num_envs=1, decimation=4, physics_dt=0.005)
    col = SubstepForceCollector(env)
    col.install()
    col.begin_control_step(0, np.zeros((1, 3), dtype=np.float32), np.zeros((1, 3), dtype=np.float32))
    env.scene.update(env.physics_dt)  # only 1 of 4 substeps
    with pytest.raises(RuntimeError, match="Expected exactly decimation=4"):
        col.end_control_step(np.array([True]), np.array([False]), np.array([False]))
    col.uninstall()


def test_validator_catches_nonfinite_and_invalid_reset_mask(tmp_path: Path):
    env = MockEnv(num_envs=1, decimation=2, physics_dt=0.005)
    col = SubstepForceCollector(env)
    col.install()
    for step in range(3):
        col.begin_control_step(step, np.zeros((1, 3), dtype=np.float32), np.zeros((1, 3), dtype=np.float32))
        env.simulate_control_step()
        col.end_control_step(np.array([True]), np.array([False]), np.array([False]))
    col.uninstall()
    arrays = col.stack_arrays()
    # Inject NaN and non-monotone valid mask
    arrays["foot_forces_w"][2, 0, 0, 2] = np.nan
    arrays["valid"][1, 0] = False
    arrays["valid"][2, 0] = True

    npz_p = tmp_path / "bad.npz"
    meta_p = tmp_path / "bad_meta.json"
    np.savez_compressed(npz_p, **arrays)
    meta_p.write_text(json.dumps({"physics_dt_s": 0.005, "sensor_update_period_s": 0.02}), encoding="utf-8")

    rep = validate_dataset(npz_p, meta_p)
    assert not rep["passed"]
    assert any("Non-finite" in e for e in rep["errors"])
    assert any("valid mask became True again" in e for e in rep["errors"])
    assert any("downsampling risk" in w for w in rep["warnings"])


def test_cli_smoke_flag():
    args = parse_args(["--checkpoint", "a.pt", "--output-dir", "out", "--smoke"])
    assert args.speeds == [0.5] and args.num_envs == 2 and args.duration == 2.0
