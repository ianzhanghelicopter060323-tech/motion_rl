"""Unit tests for E3b G1 sole geometry, load extractor, and 1D free-sinkage bench."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from free_sinkage_bench import run_free_sinkage_1d, scale_mud_strength, static_alpha_min
from load_extractor import (
    G1SoleGeometry,
    build_assumed_contralateral_suction_pulse,
    effective_sole_area_tilted,
    extract_g1_load_profile,
)
from params import TABLE_S1_VERTICAL, UnresolvedAssumptions


def test_g1_sole_geometry_flat_and_tilted():
    sole = G1SoleGeometry()
    assert math.isclose(sole.flat_area, 0.013297407, rel_tol=1e-6)

    # Flat submerged below z=0
    area_flat, depth_flat, cos_flat = effective_sole_area_tilted(
        np.array([0.0, 0.0, 0.01]), np.array([1.0, 0.0, 0.0, 0.0]), mud_surface_z=0.0, sole=sole
    )
    assert math.isclose(cos_flat, 1.0, rel_tol=1e-12)
    assert math.isclose(area_flat, sole.flat_area, rel_tol=1e-6)
    assert math.isclose(depth_flat, 0.034424 - 0.01, rel_tol=1e-6)

    # Tilted 20 deg pitch around y-axis: cos(tilt) = cos(20 deg) < 1, projected area strictly smaller
    ang = math.radians(20.0)
    q_pitch = np.array([math.cos(ang / 2), 0.0, math.sin(ang / 2), 0.0])
    area_tilt, _, cos_tilt = effective_sole_area_tilted(
        np.array([0.0, 0.0, 0.0]), q_pitch, mud_surface_z=0.0, sole=sole
    )
    assert math.isclose(cos_tilt, math.cos(ang), rel_tol=1e-9)
    assert 0.0 < area_tilt < sole.flat_area


def test_free_sinkage_gravity_counted_once_equilibrium_and_convergence():
    """Under constant F_load, F_mud converges to F_load (not F_load + m*g), with dt convergence."""
    p = scale_mud_strength(TABLE_S1_VERTICAL[25], 2.0, "test")
    assump = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)
    S_e = G1SoleGeometry().flat_area
    z_eq = 0.025
    F_const = S_e * p.alpha * ((z_eq / assump.Lc) ** p.n)

    t = np.linspace(0.0, 4.0, 401)
    F = np.full_like(t, F_const)

    # 1) Full elastoplastic model: equilibrium reaction F_mud -> F_const (proving gravity NOT double-counted)
    r_coarse, _ = run_free_sinkage_1d(t, F, p, area_m2=S_e, assumptions=assump, dt_s=1e-3, group_type="extrapolated", scale_k=2.0)
    r_fine, tr = run_free_sinkage_1d(t, F, p, area_m2=S_e, assumptions=assump, dt_s=2.5e-4, group_type="extrapolated", scale_k=2.0)

    assert abs(tr["F_mud_N"][-1] - F_const) < 2.0  # If m*g (~316 N) were double-counted, error would be ~316 N
    assert abs(r_fine.end_sink_vel_mps) < 2e-3
    assert abs(r_coarse.max_sinkage_m - r_fine.max_sinkage_m) < 5e-4
    assert not r_fine.hard_bottom_hit

    # 2) Pure bearing + viscous (eta_m=0, sigma_Y=0): exact analytic sinkage z -> z_eq
    from dataclasses import replace
    p_pure = replace(p, eta_m=0.0, sigma_Y_table=0.0)
    _, tr_pure = run_free_sinkage_1d(t, F, p_pure, area_m2=S_e, assumptions=assump, dt_s=5e-4, group_type="extrapolated", scale_k=2.0)
    assert abs(tr_pure["z_m"][-1] - z_eq) < 5e-4


def test_hard_bottom_control_never_classified_as_self_bearing():
    p = TABLE_S1_VERTICAL[25]  # Too soft for 316 N at 4 cm -> hits 2 cm hard bottom
    S_e = G1SoleGeometry().flat_area
    t = np.linspace(0.0, 1.0, 201)
    F = np.full_like(t, 350.0)
    res, _ = run_free_sinkage_1d(
        t, F, p, area_m2=S_e, z_max_allowed_m=0.04, hard_bottom_z_m=0.02,
        dt_s=5e-4, group_type="literature",
    )
    assert res.hard_bottom_hit
    assert res.hard_bottom_max_force_N > 50.0
    assert res.region == "hard_bottom_control"


def test_static_alpha_min_formula():
    a_min = static_alpha_min(F_design_N=400.0, area_m2=0.013297407, z_max_m=0.04, Lc_m=0.08, n=0.53)
    expected = 400.0 / (0.013297407 * (0.5 ** 0.53))
    assert math.isclose(a_min, expected, rel_tol=1e-12)


def test_load_extractor_separates_startup_and_collisions(tmp_path: Path):
    T = 400
    dt = 0.005
    t = np.arange(1, T + 1) * dt
    mass = np.full((T, 1), 32.23893)
    mg = 32.23893 * 9.81
    f_feet = np.zeros((T, 1, 2, 3))
    # Startup spike at t < 0.2s
    f_feet[:40, 0, 0, 2] = 600.0
    # Alternating steady walking after t=1.0s
    for k in range(40, T):
        if (k // 40) % 2 == 0:
            f_feet[k, 0, 0, 2] = mg
        else:
            f_feet[k, 0, 1, 2] = mg
    other_norm = np.zeros((T, 1))
    other_norm[250, 0] = 50.0  # Inject one other-body collision

    npz_p = tmp_path / "e3a_mock.npz"
    meta_p = tmp_path / "e3a_mock_meta.json"
    np.savez_compressed(
        npz_p,
        time_s=t, dt_s=np.full(T, dt),
        valid=np.ones((T, 1), dtype=bool),
        total_mass_kg=mass,
        foot_forces_w=f_feet,
        other_net_force_w=np.zeros((T, 1, 3)),
        other_force_max_norm=other_norm,
        com_vel_w=np.zeros((T, 1, 3)),
        foot_pos_w=np.zeros((T, 1, 2, 3)),
        foot_quat_wxyz=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T, 1, 2, 1)),
    )
    meta_p.write_text(json.dumps({"physics_dt_s": dt, "gravity_mps2": [0.0, 0.0, -9.81]}), encoding="utf-8")

    prof = extract_g1_load_profile(npz_p, meta_p, env_idx=0, startup_window_s=1.0)
    s = prof["summary"]
    assert s["startup_max_Fz_L_N"] == 600.0
    assert math.isclose(s["steady_max_Fz_L_N"], mg, abs_tol=1e-2)
    assert s["other_collision_substeps"] == 1
    assert s["newton_bwd_rms_steady_N"] < 1e-3
    assert s["F_req_vs_foot_rms_N"] < 1e-3
    # Complete clean steps should exclude step containing other-collision at k=250
    assert s["n_complete_clean_steps_L"] >= 1
    assert s["n_complete_clean_steps_R"] >= 1
    for st in prof["complete_steps"]:
        assert not (st["start_idx"] <= 250 < st["end_idx"])

    # Contralateral suction perturbation (0x == 0, 1x > 0, 1.5x == 1.5 * 1x)
    st0 = prof["complete_steps"][0]
    p0 = build_assumed_contralateral_suction_pulse(st0["t_local_s"], st0["contra_in_contact"], 4070.0, multiplier=0.0)
    p1 = build_assumed_contralateral_suction_pulse(st0["t_local_s"], st0["contra_in_contact"], 4070.0, multiplier=1.0)
    p15 = build_assumed_contralateral_suction_pulse(st0["t_local_s"], st0["contra_in_contact"], 4070.0, multiplier=1.5)
    assert np.all(p0 == 0.0)
    assert float(np.max(p1)) > 40.0
    assert np.allclose(p15, 1.5 * p1)


def test_e3b_pipeline_end_to_end_on_mock_tree(tmp_path: Path):
    """End-to-end smoke test of run_e3b_pipeline on a synthetic E3a directory tree."""
    from run_e3b_bearing import CHECKPOINTS, SPEED_KEYS, run_e3b_pipeline

    in_dir = tmp_path / "E3a_mock"
    out_dir = tmp_path / "E3b_out"
    T = 400
    dt = 0.005
    t = np.arange(1, T + 1) * dt
    mass = np.full((T, 1), 32.23893)
    mg = 32.23893 * 9.81

    for ckpt in CHECKPOINTS:
        cdir = in_dir / ckpt
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "manifest.json").write_text(json.dumps({"checkpoint": ckpt, "mock": True}), encoding="utf-8")
        for sk in SPEED_KEYS:
            f_feet = np.zeros((T, 1, 2, 3))
            f_feet[:20, 0, 0, 2] = 550.0  # startup spike
            for k in range(20, T):
                if (k // 40) % 2 == 0:
                    f_feet[k, 0, 0, 2] = mg
                else:
                    f_feet[k, 0, 1, 2] = mg
            np.savez_compressed(
                cdir / f"{sk}.npz",
                time_s=t, dt_s=np.full(T, dt),
                valid=np.ones((T, 1), dtype=bool),
                total_mass_kg=mass,
                foot_forces_w=f_feet,
                other_net_force_w=np.zeros((T, 1, 3)),
                other_force_max_norm=np.zeros((T, 1)),
                com_vel_w=np.zeros((T, 1, 3)),
                foot_pos_w=np.zeros((T, 1, 2, 3)),
                foot_quat_wxyz=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T, 1, 2, 1)),
            )
            (cdir / f"{sk}_meta.json").write_text(
                json.dumps({"physics_dt_s": dt, "gravity_mps2": [0.0, 0.0, -9.81]}),
                encoding="utf-8",
            )

    summary = run_e3b_pipeline(in_dir, out_dir)
    assert summary["n_cases_processed"] == 6
    for fname in (
        "e3b_load_summary.csv",
        "e3b_static_screening.csv",
        "e3b_dynamic_sinkage_results.csv",
        "e3b_dt_convergence.csv",
        "e3b_summary.json",
        "fig_e3b_bearing_boundary.png",
        "fig_e3b_time_history.png",
        "report_e3b_bearing.md",
    ):
        assert (out_dir / fname).exists() and (out_dir / fname).stat().st_size > 0

