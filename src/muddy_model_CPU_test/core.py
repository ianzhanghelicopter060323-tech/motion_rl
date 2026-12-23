"""Core CPU implementation of Chen 2026 vertical D4-A and restricted linear horizontal models.

Implements:
- Stable D1/D2 exponential integrator for (xi, q) with symmetric negative-exponent kernel K(a,b,h)
- Midpoint-frozen D3 suction update for s
- D4-A vertical contact state machine with linear mud-surface crossing split
- Restricted linear push-hold-retract horizontal model (Modes A & B) with atomic state rollback
  and explicit rejection of unclosed inputs (turning, crossing origin, re-pushing, intra-step reversal)
- Combined 3D restricted model outputting (Fx, Fy, Fz) with atomic state rollback on error
"""

import copy
from dataclasses import dataclass
import math
from typing import Optional, Tuple

from params import FootGeometry, MudConstitutiveParams, UnresolvedAssumptions


class UnclosedInputError(ValueError):
    """Raised when an input trajectory violates the mathematically closed model domain."""


def exp1m_neg(x: float) -> float:
    """Compute E(x) = 1 - exp(-x) accurately for small x >= 0."""
    return -math.expm1(-x)


def stable_conv_kernel(a: float, b: float, h: float) -> float:
    """Compute K(a, b, h) = int_0^h exp(-b*(h-t) - a*t) dt without overflow or cancellation."""
    if h < 0.0:
        raise ValueError(f"Step size h must be >= 0, got {h}")
    if h == 0.0:
        return 0.0
    diff = abs(a - b)
    if diff * h < 1e-12:
        avg = 0.5 * (a + b)
        return h * math.exp(-avg * h) * (1.0 + (diff * h) ** 2 / 24.0)
    m = min(a, b)
    return math.exp(-m * h) * exp1m_neg(diff * h) / diff


def gate_H(r: float, nu: float) -> float:
    """Retraction gate H_nu(r) = 0.5 * (1 - tanh(r / nu))."""
    return 0.5 * (1.0 - math.tanh(r / nu))


def seal_phi(gamma: float, gamma0: float, eps: float) -> float:
    """Sealing state phi_eps(gamma) = 0.5 * (1 - tanh((gamma - gamma0) / eps))."""
    return 0.5 * (1.0 - math.tanh((gamma - gamma0) / eps))


def step_thixotropy(
    xi0: float,
    q0: float,
    r: float,
    h: float,
    ka: float,
    kr: float,
    lam: float,
    eta_m: float,
) -> Tuple[float, float]:
    """Exact joint update of (xi, q) over a constant-rate step h > 0."""
    a = ka + kr * abs(r)
    b = 1.0 / lam
    X = ka / a
    xi1 = X + (xi0 - X) * math.exp(-a * h)
    K = stable_conv_kernel(a, b, h)
    q1 = math.exp(-b * h) * q0 + eta_m * r * (X * exp1m_neg(b * h) + b * (xi0 - X) * K)
    return xi1, q1


def step_suction(
    s0: float,
    gamma_mid: float,
    gamma0: float,
    h: float,
    tau_build: float,
    tau_leak: float,
    eps: float,
    sigma_Y: float,
) -> float:
    """Exponential midpoint update of suction stress s over step h."""
    if sigma_Y == 0.0 and s0 == 0.0:
        return 0.0
    phi = seal_phi(gamma_mid, gamma0, eps)
    A = phi / tau_build + (1.0 - phi) / tau_leak
    B = -phi * sigma_Y / tau_build
    return s0 + exp1m_neg(A * h) * (B / A - s0)


@dataclass
class ChannelState:
    in_contact: bool = False
    xi: float = 1.0
    q: float = 0.0
    s: float = 0.0
    suction_active: bool = False
    gamma0: float = 0.0
    last_phase: str = "none"  # "none", "push", "retract"


@dataclass
class ChannelOutput:
    sigma_b: float
    sigma_th: float
    sigma_s_raw: float
    sigma_s_gated: float
    sigma_tot: float
    xi: float
    q: float
    s: float
    in_contact: bool
    suction_active: bool
    gamma0: float


class ScalarMudChannel:
    """1D scalar constitutive channel following D4-A event rules with linear surface crossing split."""

    def __init__(
        self,
        params: MudConstitutiveParams,
        assumptions: UnresolvedAssumptions,
        sigma_Y_mode: str = "table",
        vel_tol: float = 1e-12,
        depth_tol: float = 1e-12,
    ):
        self.params = params
        self.assumptions = assumptions
        self.sigma_Y_mode = sigma_Y_mode
        self.sigma_Y = params.resolve_sigma_Y(sigma_Y_mode)
        self.ka = 1.0 / assumptions.Tr
        self.kr = 1.0 / (assumptions.Tr * params.gdot_c)
        self.vel_tol = vel_tol
        self.depth_tol = depth_tol
        self.state = ChannelState()

    def reset(self) -> None:
        self.state = ChannelState()

    def eval_current_stress(self, d: float, u: float, in_contact: bool) -> ChannelOutput:
        """Evaluate stress at current state without mutating internal variables."""
        if not in_contact:
            return ChannelOutput(
                sigma_b=0.0, sigma_th=0.0, sigma_s_raw=0.0, sigma_s_gated=0.0,
                sigma_tot=0.0, xi=self.state.xi, q=self.state.q, s=self.state.s,
                in_contact=False, suction_active=self.state.suction_active,
                gamma0=self.state.gamma0,
            )
        Lc = self.assumptions.Lc
        gamma = max(0.0, d / Lc)
        r = u / Lc
        sigma_b = self.params.alpha * (gamma ** self.params.n) if gamma > 0.0 else 0.0
        sigma_th = self.state.q + self.params.eta_inf * r
        H = gate_H(r, self.assumptions.nu)
        sigma_s_gated = H * self.state.s
        sigma_tot = sigma_b + sigma_th + sigma_s_gated
        return ChannelOutput(
            sigma_b=sigma_b,
            sigma_th=sigma_th,
            sigma_s_raw=self.state.s,
            sigma_s_gated=sigma_s_gated,
            sigma_tot=sigma_tot,
            xi=self.state.xi,
            q=self.state.q,
            s=self.state.s,
            in_contact=True,
            suction_active=self.state.suction_active,
            gamma0=self.state.gamma0,
        )

    def _step_contact_substep(
        self,
        d0: float,
        u0: float,
        d1: float,
        u1: float,
        h: float,
        d_mid: float,
        u_mid: float,
        release_on_zero: bool,
    ) -> Tuple[ChannelOutput, Optional[ChannelOutput]]:
        if not self.state.in_contact:
            self.state = ChannelState(
                in_contact=True, xi=1.0, q=0.0, s=0.0,
                suction_active=False, gamma0=0.0, last_phase="none",
            )

        Lc = self.assumptions.Lc
        r_mid = u_mid / Lc
        gamma0_start = max(0.0, d0 / Lc)
        gamma_mid = max(0.0, d_mid / Lc)

        if u_mid > self.vel_tol:
            step_phase = "push"
        elif u_mid < -self.vel_tol:
            step_phase = "retract"
        else:
            step_phase = "hold"

        if step_phase == "retract":
            if self.state.last_phase != "retract":
                self.state.suction_active = True
                self.state.gamma0 = gamma0_start
            self.state.last_phase = "retract"
        elif step_phase == "push":
            self.state.last_phase = "push"

        xi1, q1 = step_thixotropy(
            self.state.xi, self.state.q, r_mid, h,
            self.ka, self.kr, self.params.lam, self.params.eta_m,
        )
        if self.state.suction_active and self.sigma_Y_mode != "none":
            s1 = step_suction(
                self.state.s, gamma_mid, self.state.gamma0, h,
                self.params.tau_build, self.params.tau_leak, self.params.eps, self.sigma_Y,
            )
        else:
            s1 = 0.0

        self.state.xi = xi1
        self.state.q = q1
        self.state.s = s1

        left_out = self.eval_current_stress(d1, u1, in_contact=True)

        if release_on_zero and d1 <= self.depth_tol and (u1 <= self.vel_tol or d0 > self.depth_tol):
            self.reset()
            zero_out = self.eval_current_stress(0.0, 0.0, in_contact=False)
            return zero_out, left_out

        return left_out, None

    def step(
        self,
        d0: float,
        u0: float,
        d1: float,
        u1: float,
        h: float,
        d_mid: Optional[float] = None,
        u_mid: Optional[float] = None,
        release_on_zero: bool = True,
    ) -> Tuple[ChannelOutput, Optional[ChannelOutput]]:
        """Advance channel over [t0, t1] with automatic linear splitting across d = 0."""
        if h <= 0.0:
            raise ValueError(f"Step size h must be > 0, got {h}")

        # Case 1: Entirely airborne (d0 <= 0, d1 <= 0, and midpoint <= 0)
        dm_check = 0.5 * (d0 + d1) if d_mid is None else d_mid
        if d0 <= self.depth_tol and d1 <= self.depth_tol and dm_check <= self.depth_tol:
            if self.state.in_contact:
                left_out = self.eval_current_stress(0.0, u0, in_contact=True)
                self.reset()
                return self.eval_current_stress(0.0, 0.0, in_contact=False), left_out
            return self.eval_current_stress(0.0, 0.0, in_contact=False), None

        # Case 2: Linear crossing from airborne (d0 < 0) into mud (d1 > 0)
        if d0 < -self.depth_tol and d1 > self.depth_tol:
            frac_air = -d0 / (d1 - d0)
            h_eff = (1.0 - frac_air) * h
            u_entry = u0 + frac_air * (u1 - u0)
            u_eff_mid = 0.5 * (u_entry + u1) if u_mid is None else u_mid
            return self._step_contact_substep(
                0.0, u_entry, d1, u1, h_eff, 0.5 * d1, u_eff_mid, release_on_zero=release_on_zero
            )

        # Case 3: Linear crossing from mud (d0 > 0) to airborne (d1 < 0)
        if d0 > self.depth_tol and d1 < -self.depth_tol:
            frac_contact = d0 / (d0 - d1)
            h_eff = frac_contact * h
            u_exit = u0 + frac_contact * (u1 - u0)
            u_eff_mid = 0.5 * (u0 + u_exit) if u_mid is None else u_mid
            return self._step_contact_substep(
                d0, u0, 0.0, u_exit, h_eff, 0.5 * d0, u_eff_mid, release_on_zero=True
            )

        # Case 4: Fully in contact (d0 >= 0, d1 >= 0)
        dm = 0.5 * (d0 + d1) if d_mid is None else d_mid
        um = 0.5 * (u0 + u1) if u_mid is None else u_mid
        return self._step_contact_substep(
            max(0.0, d0), u0, max(0.0, d1), u1, h, max(0.0, dm), um, release_on_zero=release_on_zero
        )


class VerticalD4AModel:
    """Vertical 1D flat-foot mud model using D4-A baseline."""

    def __init__(
        self,
        params: MudConstitutiveParams,
        foot: FootGeometry = FootGeometry(),
        assumptions: UnresolvedAssumptions = UnresolvedAssumptions(),
        sigma_Y_mode: str = "table",
    ):
        self.params = params
        self.foot = foot
        self.assumptions = assumptions
        self.sigma_Y_mode = sigma_Y_mode
        self.channel = ScalarMudChannel(params, assumptions, sigma_Y_mode=sigma_Y_mode)

    def reset(self) -> None:
        self.channel.reset()

    def step(
        self,
        z0: float,
        u0: float,
        z1: float,
        u1: float,
        h: float,
        z_mid: Optional[float] = None,
        u_mid: Optional[float] = None,
    ) -> Tuple[float, ChannelOutput, Optional[ChannelOutput]]:
        """Advance vertical model; returns (Fz, end_output, left_limit_ChannelOutput_if_released)."""
        out, left = self.channel.step(z0, u0, z1, u1, h, d_mid=z_mid, u_mid=u_mid, release_on_zero=True)
        Fz = self.foot.area * out.sigma_tot
        return Fz, out, left


@dataclass
class HorizontalStepResult:
    Fx: float
    Fy: float
    sigma_x: float
    sigma_y: float
    d: float
    u_line: float
    power: float
    reached_origin_left_limit: bool


class HorizontalLineModel:
    """Restricted linear push-hold-retract horizontal model (e1-trajectory §5) with atomic rollback."""

    def __init__(
        self,
        params: MudConstitutiveParams,
        foot: FootGeometry = FootGeometry(),
        assumptions: UnresolvedAssumptions = UnresolvedAssumptions(),
        mode: str = "B",
        sigma_Y_mode: str = "table",
        line_tol: float = 1e-9,
        origin_tol: float = 1e-12,
    ):
        if mode not in ("A", "B"):
            raise ValueError(f"Horizontal mode must be 'A' or 'B', got {mode!r}")
        self.params = params
        self.foot = foot
        self.assumptions = assumptions
        self.mode = mode
        self.sigma_Y_mode = sigma_Y_mode
        self.line_tol = line_tol
        self.origin_tol = origin_tol

        self.ch_x = ScalarMudChannel(params, assumptions, sigma_Y_mode=sigma_Y_mode)
        self.ch_y = ScalarMudChannel(params, assumptions, sigma_Y_mode=sigma_Y_mode)
        self.ch_shared = ScalarMudChannel(params, assumptions, sigma_Y_mode=sigma_Y_mode)

        self.p0: Optional[Tuple[float, float]] = None
        self.a: Optional[Tuple[float, float]] = None
        self.retract_started: bool = False

    def snapshot(self) -> dict:
        return {
            "ch_x": copy.deepcopy(self.ch_x.state),
            "ch_y": copy.deepcopy(self.ch_y.state),
            "ch_shared": copy.deepcopy(self.ch_shared.state),
            "p0": self.p0,
            "a": self.a,
            "retract_started": self.retract_started,
        }

    def restore(self, snap: dict) -> None:
        self.ch_x.state = copy.deepcopy(snap["ch_x"])
        self.ch_y.state = copy.deepcopy(snap["ch_y"])
        self.ch_shared.state = copy.deepcopy(snap["ch_shared"])
        self.p0 = snap["p0"]
        self.a = snap["a"]
        self.retract_started = snap["retract_started"]

    def reset(self) -> None:
        self.ch_x.reset()
        self.ch_y.reset()
        self.ch_shared.reset()
        self.p0 = None
        self.a = None
        self.retract_started = False

    def initialize_line(self, p0: Tuple[float, float], direction: Tuple[float, float]) -> None:
        norm = math.hypot(direction[0], direction[1])
        if norm < 1e-12:
            raise UnclosedInputError("Direction vector 'a' must be non-zero.")
        self.reset()
        self.p0 = (float(p0[0]), float(p0[1]))
        self.a = (direction[0] / norm, direction[1] / norm)

    def _project_pos(self, p: Tuple[float, float]) -> float:
        assert self.p0 is not None and self.a is not None
        dx = p[0] - self.p0[0]
        dy = p[1] - self.p0[1]
        ax, ay = self.a
        d = dx * ax + dy * ay
        lat_err = math.hypot(dx - d * ax, dy - d * ay)
        if lat_err > self.line_tol:
            raise UnclosedInputError(
                f"Turning / off-line horizontal motion rejected: lateral deviation={lat_err:.3e} m > {self.line_tol}"
            )
        if d < -self.origin_tol:
            raise UnclosedInputError(f"Crossing horizontal origin rejected: d={d:.3e} m < 0")
        return max(0.0, d)

    def _project_vel(self, v: Tuple[float, float]) -> float:
        assert self.a is not None
        ax, ay = self.a
        u_line = v[0] * ax + v[1] * ay
        v_lat = math.hypot(v[0] - u_line * ax, v[1] - u_line * ay)
        if v_lat > self.line_tol:
            raise UnclosedInputError(
                f"Off-line horizontal velocity rejected: lateral speed={v_lat:.3e} m/s > {self.line_tol}"
            )
        return u_line

    def step(
        self,
        p0_step: Tuple[float, float],
        v0_step: Tuple[float, float],
        p1_step: Tuple[float, float],
        v1_step: Tuple[float, float],
        z1: float,
        h: float,
        p_mid: Optional[Tuple[float, float]] = None,
        v_mid: Optional[Tuple[float, float]] = None,
    ) -> HorizontalStepResult:
        snap = self.snapshot()
        try:
            if z1 < -self.origin_tol:
                raise UnclosedInputError(f"Negative immersion depth z1={z1:.3e} m rejected.")
            if z1 <= self.origin_tol:
                self.reset()
                return HorizontalStepResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)

            if self.p0 is None:
                v_init = v_mid if v_mid is not None else (
                    0.5 * (v0_step[0] + v1_step[0]), 0.5 * (v0_step[1] + v1_step[1])
                )
                dp = (p1_step[0] - p0_step[0], p1_step[1] - p0_step[1])
                if math.hypot(v_init[0], v_init[1]) < 1e-12 and math.hypot(dp[0], dp[1]) < 1e-12:
                    if p_mid is not None and math.hypot(p_mid[0] - p0_step[0], p_mid[1] - p0_step[1]) >= 1e-12:
                        raise UnclosedInputError("Non-monotone excursion via p_mid with zero net displacement rejected.")
                    return HorizontalStepResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)
                dir_vec = v_init if math.hypot(v_init[0], v_init[1]) >= 1e-12 else dp
                self.initialize_line(p0_step, dir_vec)

            d0 = self._project_pos(p0_step)
            d1 = self._project_pos(p1_step)
            u0 = self._project_vel(v0_step)
            u1 = self._project_vel(v1_step)
            # Validate p_mid and v_mid independently (never ignore either)
            dm = self._project_pos(p_mid) if p_mid is not None else 0.5 * (d0 + d1)
            um = self._project_vel(v_mid) if v_mid is not None else 0.5 * (u0 + u1)

            # Reject unsplit intra-step reversal
            if (u0 > 1e-9 and u1 < -1e-9) or (u0 < -1e-9 and u1 > 1e-9):
                raise UnclosedInputError(
                    f"Unsplit intra-step velocity reversal rejected: u0={u0:.3e}, u1={u1:.3e}"
                )
            if (dm - d0) * (d1 - dm) < -(1e-9 ** 2):
                raise UnclosedInputError(
                    f"Non-monotone intra-step position reversal rejected: d0={d0:.4e}, dm={dm:.4e}, d1={d1:.4e}"
                )

            if um < -1e-12 or (d1 - d0) < -1e-12:
                self.retract_started = True
            elif (um > 1e-12 or (d1 - d0) > 1e-12) and self.retract_started:
                raise UnclosedInputError(
                    "Re-pushing after horizontal retraction is outside the closed single push-hold-retract protocol."
                )

            assert self.a is not None
            ax, ay = self.a
            wx = ax * abs(ax)
            wy = ay * abs(ay)

            if self.mode == "B":
                out_s, _ = self.ch_shared.step(d0, u0, d1, u1, h, d_mid=dm, u_mid=um, release_on_zero=False)
                sigma_x = out_s.sigma_tot
                sigma_y = out_s.sigma_tot
            else:
                if abs(ax) > 1e-12:
                    out_x, _ = self.ch_x.step(
                        abs(ax) * d0, abs(ax) * u0, abs(ax) * d1, abs(ax) * u1, h,
                        d_mid=abs(ax) * dm, u_mid=abs(ax) * um, release_on_zero=False,
                    )
                    sigma_x = out_x.sigma_tot
                else:
                    sigma_x = 0.0
                if abs(ay) > 1e-12:
                    out_y, _ = self.ch_y.step(
                        abs(ay) * d0, abs(ay) * u0, abs(ay) * d1, abs(ay) * u1, h,
                        d_mid=abs(ay) * dm, u_mid=abs(ay) * um, release_on_zero=False,
                    )
                    sigma_y = out_y.sigma_tot
                else:
                    sigma_y = 0.0

            C = z1 * (self.foot.L * sigma_x + self.foot.W * sigma_y)
            Fx = -C * wx
            Fy = -C * wy
            power = Fx * v1_step[0] + Fy * v1_step[1]
            reached_origin = self.retract_started and (d1 <= self.origin_tol)
            return HorizontalStepResult(
                Fx=Fx, Fy=Fy, sigma_x=sigma_x, sigma_y=sigma_y,
                d=d1, u_line=u1, power=power, reached_origin_left_limit=reached_origin,
            )
        except Exception:
            self.restore(snap)
            raise


class CombinedMud3DModel:
    """Superposition of VerticalD4AModel and HorizontalLineModel with crossing split and atomic rollback."""

    def __init__(
        self,
        vert_params: MudConstitutiveParams,
        horiz_params: MudConstitutiveParams,
        foot: FootGeometry = FootGeometry(),
        assumptions: UnresolvedAssumptions = UnresolvedAssumptions(),
        horiz_mode: str = "B",
        vert_sigma_Y_mode: str = "table",
        horiz_sigma_Y_mode: str = "table",
    ):
        self.vert = VerticalD4AModel(vert_params, foot, assumptions, sigma_Y_mode=vert_sigma_Y_mode)
        self.horiz = HorizontalLineModel(
            horiz_params, foot, assumptions, mode=horiz_mode, sigma_Y_mode=horiz_sigma_Y_mode
        )

    def reset(self) -> None:
        self.vert.reset()
        self.horiz.reset()

    def step(
        self,
        pos0: Tuple[float, float, float],
        vel0: Tuple[float, float, float],
        pos1: Tuple[float, float, float],
        vel1: Tuple[float, float, float],
        h: float,
        pos_mid: Optional[Tuple[float, float, float]] = None,
        vel_mid: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[float, float, float, Optional[ChannelOutput]]:
        """pos = (x, y, z_depth), vel = (vx, vy, u_z_down). Atomic: rolls back all state on error."""
        v_snap = copy.deepcopy(self.vert.channel.state)
        h_snap = self.horiz.snapshot()
        try:
            z0, z1 = pos0[2], pos1[2]
            tol = self.vert.channel.depth_tol

            # Synchronize horizontal start/duration on linear air->mud entry crossing
            h_eff = h
            p0_h = (pos0[0], pos0[1])
            v0_h = (vel0[0], vel0[1])
            p1_h = (pos1[0], pos1[1])
            v1_h = (vel1[0], vel1[1])
            pm_h = (pos_mid[0], pos_mid[1]) if pos_mid is not None else None
            vm_h = (vel_mid[0], vel_mid[1]) if vel_mid is not None else None

            if z0 < -tol and z1 > tol:
                frac_air = -z0 / (z1 - z0)
                h_eff = (1.0 - frac_air) * h
                p0_h = (pos0[0] + frac_air * (pos1[0] - pos0[0]), pos0[1] + frac_air * (pos1[1] - pos0[1]))
                v0_h = (vel0[0] + frac_air * (vel1[0] - vel0[0]), vel0[1] + frac_air * (vel1[1] - vel0[1]))
                pm_h = None

            zm = pos_mid[2] if pos_mid is not None else None
            um = vel_mid[2] if vel_mid is not None else None
            Fz, v_out, v_left = self.vert.step(z0, vel0[2], z1, vel1[2], h, z_mid=zm, u_mid=um)

            if not v_out.in_contact:
                self.horiz.reset()
                return 0.0, 0.0, 0.0, v_left

            h_res = self.horiz.step(p0_h, v0_h, p1_h, v1_h, max(0.0, z1), h_eff, p_mid=pm_h, v_mid=vm_h)
            return h_res.Fx, h_res.Fy, Fz, v_left
        except Exception:
            self.vert.channel.state = v_snap
            self.horiz.restore(h_snap)
            raise
