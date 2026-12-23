"""Unit & regression tests for Chen 2026 CPU mud model (V / H / 3D / crossing / rollback)."""

import copy
import math
import pytest
from scipy.integrate import solve_ivp

from core import (
    CombinedMud3DModel,
    HorizontalLineModel,
    UnclosedInputError,
    VerticalD4AModel,
    step_suction,
    step_thixotropy,
)
from params import TABLE_S1_VERTICAL, TABLE_S2_HORIZONTAL, UnresolvedAssumptions


def test_degenerate_denominator_regression_and_two_half_steps():
    """e1-math §6: a in {0.1, 1-1e-12, 1, 1+1e-12, 10}, b=1, X=0.4, eta_m*r=-0.25."""
    b = 1.0
    lam = 1.0 / b
    X = 0.4
    eta_m = 1.0
    r = -0.25
    xi0, q0 = 0.9, 0.2
    h = 1.0

    for a in [0.1, 1.0 - 1e-12, 1.0, 1.0 + 1e-12, 10.0]:
        ka = a * X
        kr = (a - ka) / abs(r)
        xi1, q1 = step_thixotropy(xi0, q0, r, h, ka, kr, lam, eta_m)
        xi_m, q_m = step_thixotropy(xi0, q0, r, h / 2.0, ka, kr, lam, eta_m)
        xi2, q2 = step_thixotropy(xi_m, q_m, r, h / 2.0, ka, kr, lam, eta_m)
        assert abs(xi1 - xi2) < 1e-14
        assert abs(q1 - q2) < 1e-14

        sol = solve_ivp(
            lambda t, y: [ka - a * y[0], -b * y[1] + b * eta_m * r * y[0]],
            (0.0, h), [xi0, q0], method="DOP853", rtol=1e-12, atol=1e-14,
        )
        assert abs(xi1 - sol.y[0, -1]) < 1e-11
        assert abs(q1 - sol.y[1, -1]) < 1e-11


def test_rest_relaxation_and_long_time_limit():
    p = TABLE_S1_VERTICAL[25]
    assump = UnresolvedAssumptions(Lc=0.08, Tr=1.0, nu=0.02)
    ka = 1.0 / assump.Tr
    kr = ka / p.gdot_c

    xi_r, q_r = step_thixotropy(0.2, 50000.0, 0.0, p.lam, ka, kr, p.lam, p.eta_m)
    assert math.isclose(xi_r, 1.0 - 0.8 * math.exp(-p.lam), rel_tol=1e-12)
    assert math.isclose(q_r, 50000.0 * math.exp(-1.0), rel_tol=1e-12)

    r = 2.5
    xi_inf, q_inf = step_thixotropy(0.85, 12000.0, r, 200.0, ka, kr, p.lam, p.eta_m)
    X_exp = p.gdot_c / (p.gdot_c + abs(r))
    assert math.isclose(xi_inf, X_exp, rel_tol=1e-10)
    assert math.isclose(q_inf, p.eta_m * r * X_exp, rel_tol=1e-10)


def test_suction_transient_vs_steady_state():
    p = TABLE_S1_VERTICAL[25]
    s1 = step_suction(0.0, gamma_mid=0.0, gamma0=1.0, h=0.1,
                      tau_build=p.tau_build, tau_leak=p.tau_leak, eps=p.eps, sigma_Y=p.sigma_Y_table)
    expected = -p.sigma_Y_table * (1.0 - math.exp(-0.1 / 0.32))
    assert math.isclose(s1, expected, rel_tol=1e-9)
    assert abs(s1 / p.sigma_Y_table) < 0.27


def test_vertical_surface_crossing_split_matches_exact_substep():
    """Regression: V25 z0=-0.01 -> z1=0.01, u=0.1, h=0.2 only contacts for 0.1 s -> 147.3800 N."""
    p = TABLE_S1_VERTICAL[25]
    m_cross = VerticalD4AModel(p)
    Fz_cross, out_cross, _ = m_cross.step(-0.01, 0.1, 0.01, 0.1, 0.2)

    m_exact = VerticalD4AModel(p)
    Fz_exact, out_exact, _ = m_exact.step(0.0, 0.1, 0.01, 0.1, 0.1)

    assert math.isclose(Fz_cross, Fz_exact, rel_tol=1e-12)
    assert math.isclose(Fz_cross, 147.3800, abs_tol=1e-3)
    assert math.isclose(out_cross.q, out_exact.q, rel_tol=1e-12)

    # Also check CombinedMud3DModel consistency across surface crossing
    c3d = CombinedMud3DModel(TABLE_S1_VERTICAL[25], TABLE_S2_HORIZONTAL[25], horiz_mode="B")
    Fx, Fy, Fz3, _ = c3d.step((0.0, 0.0, -0.01), (0.0, 0.0, 0.1), (0.0, 0.0, 0.01), (0.0, 0.0, 0.1), 0.2)
    assert math.isclose(Fz3, Fz_exact, rel_tol=1e-12)
    assert Fx == 0.0 and Fy == 0.0


def test_vertical_air_tangent_touch_and_embedded_rest_boundaries():
    p = TABLE_S1_VERTICAL[25]
    m = VerticalD4AModel(p)

    Fz, out, left = m.step(0.0, 0.0, 0.0, 0.0, 0.01)
    assert Fz == 0.0 and not out.in_contact and left is None

    # Embedded rest z(0)=0.02, u(0)=0 -> inactive suction, then direct retract locks gamma0
    m.reset()
    Fz1, out1, _ = m.step(0.02, 0.0, 0.02, 0.0, 0.01)
    assert out1.in_contact and not out1.suction_active and out1.s == 0.0 and Fz1 > 0.0
    Fz2, out2, _ = m.step(0.02, -0.05, 0.0195, -0.05, 0.01)
    assert out2.suction_active and math.isclose(out2.gamma0, 0.02 / 0.08, rel_tol=1e-12)
    assert out2.s < 0.0

    # Release to z=0 clears state and preserves full left-limit ChannelOutput
    Fz3, out3, left3 = m.step(0.0005, -0.05, 0.0, -0.05, 0.01)
    assert Fz3 == 0.0 and not out3.in_contact and left3 is not None
    assert left3.sigma_s_gated < 0.0 and left3.sigma_th < 0.0


def test_combined_3d_atomic_rollback_on_rejected_horizontal():
    """Regression: preset a=(1,0), off-line step (0,0,0)->(0,0.01,0.01) rejects without polluting vertical state."""
    c3d = CombinedMud3DModel(TABLE_S1_VERTICAL[25], TABLE_S2_HORIZONTAL[25], horiz_mode="B")
    c3d.horiz.initialize_line((0.0, 0.0), (1.0, 0.0))
    v_before = copy.deepcopy(c3d.vert.channel.state)
    h_before = c3d.horiz.snapshot()

    with pytest.raises(UnclosedInputError):
        c3d.step((0.0, 0.0, 0.0), (0.0, 0.1, 0.1), (0.0, 0.01, 0.01), (0.0, 0.1, 0.1), 0.1)

    assert c3d.vert.channel.state == v_before
    assert not c3d.vert.channel.state.in_contact
    assert c3d.horiz.snapshot() == h_before


def test_horizontal_rejects_unclosed_inputs_and_standalone_midpoints():
    p = TABLE_S2_HORIZONTAL[25]
    hmod = HorizontalLineModel(p, mode="B")

    with pytest.raises(UnclosedInputError):
        hmod.initialize_line((0.0, 0.0), (0.0, 0.0))

    # Turning off initial line rejected (and state preserved)
    hmod.initialize_line((0.0, 0.0), (1.0, 0.0))
    hmod.step((0.0, 0.0), (0.04, 0.0), (0.004, 0.0), (0.04, 0.0), z1=0.02, h=0.1)
    snap = hmod.snapshot()
    with pytest.raises(UnclosedInputError):
        hmod.step((0.004, 0.0), (0.04, 0.0), (0.008, 0.005), (0.04, 0.05), z1=0.02, h=0.1)
    assert hmod.snapshot() == snap

    # Standalone off-line p_mid rejected (even when v_mid is None)
    with pytest.raises(UnclosedInputError):
        hmod.step((0.004, 0.0), (0.04, 0.0), (0.008, 0.0), (0.04, 0.0), z1=0.02, h=0.1, p_mid=(0.006, 0.002))

    # Standalone off-line v_mid rejected (even when p_mid is None)
    with pytest.raises(UnclosedInputError):
        hmod.step((0.004, 0.0), (0.04, 0.0), (0.008, 0.0), (0.04, 0.0), z1=0.02, h=0.1, v_mid=(0.04, 0.02))

    # Non-monotone intra-step position reversal via p_mid rejected
    with pytest.raises(UnclosedInputError):
        hmod.step((0.004, 0.0), (0.02, 0.0), (0.006, 0.0), (0.02, 0.0), z1=0.02, h=0.1, p_mid=(0.010, 0.0))

    # Intra-step velocity sign reversal rejected
    with pytest.raises(UnclosedInputError):
        hmod.step((0.004, 0.0), (0.04, 0.0), (0.004, 0.0), (-0.04, 0.0), z1=0.02, h=0.1)

    # Crossing origin (d < 0) rejected
    with pytest.raises(UnclosedInputError):
        hmod.step((0.004, 0.0), (-0.08, 0.0), (-0.004, 0.0), (-0.08, 0.0), z1=0.02, h=0.1)

    # Re-pushing after retraction rejected
    hmod.step((0.004, 0.0), (-0.02, 0.0), (0.002, 0.0), (-0.02, 0.0), z1=0.02, h=0.1)
    with pytest.raises(UnclosedInputError):
        hmod.step((0.002, 0.0), (0.02, 0.0), (0.004, 0.0), (0.02, 0.0), z1=0.02, h=0.1)

    # Negative immersion depth rejected
    hmod.reset()
    with pytest.raises(UnclosedInputError):
        hmod.step((0.0, 0.0), (0.04, 0.0), (0.004, 0.0), (0.04, 0.0), z1=-0.01, h=0.1)


def test_horizontal_mirror_symmetry_and_dissipation():
    p = TABLE_S2_HORIZONTAL[25]
    for mode in ("A", "B"):
        m_pos = HorizontalLineModel(p, mode=mode)
        m_mir = HorizontalLineModel(p, mode=mode)
        th = math.radians(30.0)
        a_pos = (math.cos(th), math.sin(th))
        a_mir = (math.cos(th), -math.sin(th))
        m_pos.initialize_line((0.0, 0.0), a_pos)
        m_mir.initialize_line((0.0, 0.0), a_mir)

        v = 0.04
        r_pos = m_pos.step((0.0, 0.0), (v * a_pos[0], v * a_pos[1]),
                           (0.004 * a_pos[0], 0.004 * a_pos[1]), (v * a_pos[0], v * a_pos[1]),
                           z1=0.02, h=0.1)
        r_mir = m_mir.step((0.0, 0.0), (v * a_mir[0], v * a_mir[1]),
                           (0.004 * a_mir[0], 0.004 * a_mir[1]), (v * a_mir[0], v * a_mir[1]),
                           z1=0.02, h=0.1)
        assert math.isclose(r_pos.Fx, r_mir.Fx, rel_tol=1e-12)
        assert math.isclose(r_pos.Fy, -r_mir.Fy, rel_tol=1e-12)
        assert r_pos.power < 0.0 and r_mir.power < 0.0


def test_combined_3d_superposition_and_detachment():
    c3d = CombinedMud3DModel(TABLE_S1_VERTICAL[25], TABLE_S2_HORIZONTAL[25], horiz_mode="B")
    Fx, Fy, Fz, left = c3d.step((0.0, 0.0, 0.0), (0.02, 0.01, 0.02),
                                (0.002, 0.001, 0.002), (0.02, 0.01, 0.02), h=0.1)
    assert Fx < 0.0 and Fy < 0.0 and Fz > 0.0 and left is None
    Fx2, Fy2, Fz2, left2 = c3d.step((0.002, 0.001, 0.002), (0.0, 0.0, -0.02),
                                    (0.002, 0.001, 0.0), (0.0, 0.0, -0.02), h=0.1)
    assert Fx2 == 0.0 and Fy2 == 0.0 and Fz2 == 0.0 and left2 is not None
