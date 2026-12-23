"""Unit tests for Task B (7a45) 8-patch prescribed-angle & 3-DOF single-foot mud bench.

Verifies:
  1. Horizontal symmetry degeneration (pitch=roll=0 -> exact match to 1D flat bench, zero moments)
  2. Mirror-torque sign symmetry (negating pitch & roll negates moments, preserves F_z and z_c)
  3. Zero-force on liftoff (all patches F_z == 0, tau_pitch == tau_roll == 0 when unloaded in air)
  4. Timestep convergence (1.0 / 0.5 / 0.25 ms) on both prescribed-angle & free 3-DOF modes
  5. Gravity counted once (equilibrium F_mud == F_load, NOT F_load + m*g)
"""

import math
from pathlib import Path
import sys

import numpy as np
import pytest

THIS_DIR = Path(__file__).resolve().parent
MUD_ROOT = THIS_DIR.parent
for p in (str(THIS_DIR), str(MUD_ROOT), str(MUD_ROOT / "e3b_bearing")):
    if p not in sys.path:
        sys.path.insert(0, p)

from foot_3dof_bench import Foot3DOFConfig, run_8patch_foot_bench
from free_sinkage_bench import run_free_sinkage_1d, scale_mud_strength
from load_extractor import G1SoleGeometry
from params import TABLE_S1_VERTICAL, UnresolvedAssumptions


def test_horizontal_symmetry_degenerates_to_1d():
    p = scale_mud_strength(TABLE_S1_VERTICAL[25], 3.5, "sym")
    t = np.linspace(0.0, 0.5, 501)
    F = 350.0 * np.sin(math.pi * t / 0.5)
    zeros = np.zeros_like(t)

    r1d, tr1d = run_free_sinkage_1d(t, F, p, dt_s=5e-4, group_type="extrapolated", scale_k=3.5)
    r_pre = run_8patch_foot_bench(t, F, zeros, zeros, p, mode="prescribed_angles", dt_s=5e-4)
    r_3dof = run_8patch_foot_bench(t, F, zeros, zeros, p, mode="free_3dof", dt_s=5e-4)

    assert abs(r_pre["max_deepest_mm"] - r1d.max_sinkage_m * 1000.0) < 0.05
    assert abs(r_3dof["max_deepest_mm"] - r1d.max_sinkage_m * 1000.0) < 0.05
    assert r_pre["max_abs_tau_pitch_Nm"] < 1e-10
    assert r_pre["max_abs_tau_roll_Nm"] < 1e-10
    assert r_3dof["max_abs_tau_pitch_Nm"] < 1e-10
    assert r_3dof["max_abs_tau_roll_Nm"] < 1e-10


def test_mirror_torque_symmetry():
    p = scale_mud_strength(TABLE_S1_VERTICAL[25], 3.5, "mirror")
    t = np.linspace(0.0, 0.4, 401)
    F = np.full_like(t, 400.0)
    th = np.full_like(t, 0.12)
    ph = np.full_like(t, 0.08)

    for mode in ("prescribed_angles", "free_3dof"):
        r_pos = run_8patch_foot_bench(t, F, th, ph, p, mode=mode, dt_s=5e-4)
        r_neg = run_8patch_foot_bench(t, F, -th, -ph, p, mode=mode, dt_s=5e-4)
        tr_p, tr_n = r_pos["traces"], r_neg["traces"]
        # Mirroring angles preserves vertical z_c and F_mud, and negates both restoring moments!
        assert np.allclose(tr_p["z_c_m"], tr_n["z_c_m"], atol=1e-10)
        assert np.allclose(tr_p["F_mud_N"], tr_n["F_mud_N"], atol=1e-9)
        assert np.allclose(tr_p["tau_pitch_Nm"], -tr_n["tau_pitch_Nm"], atol=1e-9)
        assert np.allclose(tr_p["tau_roll_Nm"], -tr_n["tau_roll_Nm"], atol=1e-9)
        assert r_pos["max_abs_tau_pitch_Nm"] > 0.5
        assert r_pos["max_abs_tau_roll_Nm"] > 0.1


def test_zero_force_on_liftoff():
    p = scale_mud_strength(TABLE_S1_VERTICAL[25], 3.5, "air")
    t = np.linspace(0.0, 0.2, 201)
    F = np.zeros_like(t)
    th = np.full_like(t, 0.15)
    ph = np.full_like(t, -0.05)

    res = run_8patch_foot_bench(t, F, th, ph, p, mode="free_3dof", dt_s=5e-4, z_c_init_m=-0.05)
    tr = res["traces"]
    assert float(np.max(np.abs(tr["F_mud_N"]))) == 0.0
    assert float(np.max(np.abs(tr["tau_pitch_Nm"]))) == 0.0
    assert float(np.max(np.abs(tr["tau_roll_Nm"]))) == 0.0
    assert float(np.max(tr["area_frac"])) == 0.0


def test_timestep_convergence_prescribed_and_3dof():
    p = scale_mud_strength(TABLE_S1_VERTICAL[25], 3.5, "dt")
    t = np.linspace(0.0, 0.4, 401)
    F = 450.0 * np.sin(math.pi * t / 0.4)
    th = 0.10 * np.sin(2.0 * math.pi * t / 0.4)
    ph = 0.05 * np.cos(2.0 * math.pi * t / 0.4)

    for mode in ("prescribed_angles", "free_3dof"):
        r10 = run_8patch_foot_bench(t, F, th, ph, p, mode=mode, dt_s=1e-3)
        r05 = run_8patch_foot_bench(t, F, th, ph, p, mode=mode, dt_s=5e-4)
        r025 = run_8patch_foot_bench(t, F, th, ph, p, mode=mode, dt_s=2.5e-4)
        err_coarse = abs(r10["max_deepest_mm"] - r025["max_deepest_mm"])
        err_fine = abs(r05["max_deepest_mm"] - r025["max_deepest_mm"])
        assert err_fine < 0.25  # < 0.25 mm convergence
        assert err_fine <= err_coarse + 1e-4


def test_gravity_counted_once_equilibrium():
    p = scale_mud_strength(TABLE_S1_VERTICAL[25], 2.0, "grav")
    t = np.linspace(0.0, 4.0, 401)
    F_const = 300.0
    F = np.full_like(t, F_const)
    zeros = np.zeros_like(t)
    res = run_8patch_foot_bench(t, F, zeros, zeros, p, mode="free_3dof", dt_s=5e-4)
    # If gravity (~316 N) were double-counted, F_mud would converge to ~616 N instead of 300 N
    assert abs(res["traces"]["F_mud_N"][-1] - F_const) < 2.0


def test_just_touching_init_and_zero_target_depth_leakage():
    """Verify default z_c_init puts deepest patch at 0.0 and ignores any external depth shift."""
    from foot_3dof_bench import just_touching_z_c0
    p = scale_mud_strength(TABLE_S1_VERTICAL[25], 3.5, "noleak")
    t = np.linspace(0.0, 0.3, 301)
    F = 400.0 * np.sin(math.pi * t / 0.3)
    th = np.full_like(t, 0.15)
    ph = np.full_like(t, -0.06)

    # Just-touching initial condition depends ONLY on (th[0], ph[0]) -> deepest patch starts at exactly 0.0
    z_c0 = just_touching_z_c0(float(th[0]), float(ph[0]))
    assert z_c0 < 0.0  # tilted sole center starts ABOVE z=0 so deepest corner touches z=0

    r_a = run_8patch_foot_bench(t, F, th, ph, p, mode="free_3dof", dt_s=5e-4, z_c_init_m=None)
    assert abs(r_a["traces"]["z_deep_m"][0]) < 1e-12
    assert r_a["angle_limit_hits"] == 0
    assert r_a["air_vel_clamp_hits"] == 0
    # Calling again with identical (F, th, ph) (regardless of any unpassed whole-body depth) gives bit-identical output
    r_b = run_8patch_foot_bench(t, F, th, ph, p, mode="free_3dof", dt_s=5e-4)
    assert np.array_equal(r_a["traces"]["z_deep_m"], r_b["traces"]["z_deep_m"])
    assert np.array_equal(r_a["traces"]["z_c_m"], r_b["traces"]["z_c_m"])

