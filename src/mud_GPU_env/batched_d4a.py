"""Batched PyTorch implementation of frozen D4-A ScalarMudChannel (Mud Model V1.0).

Design guarantees:
  - Strictly mirrors `src/muddy_model_CPU_test/core.py::ScalarMudChannel` equations,
    units (SI), retraction gate, thixotropy exponential integrator, midpoint suction,
    reversal detection, linear d=0 surface crossing split, and airborne reset.
  - Zero per-env Python loops and zero host-device transfers (.item()/.cpu()/.numpy())
    in the `step()` hot path.
  - Supports arbitrary batch shapes (e.g., `(E,)` or `(E, 2, 8)`), `cpu`/`cuda` devices,
    `torch.float64`/`torch.float32` dtypes, and partial `reset(env_ids)`.

Coordinate & sign convention:
  - Depth `d` [m]: downward penetration into mud is positive (`d > 0` in mud, `d <= 0` in air).
  - Velocity `u` [m/s]: downward intrusion speed is positive (`u > 0` push, `u < 0` retract).
  - Stress `sigma_tot` [Pa]: upward resisting stress is positive; suction contributes negative stress.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from .params import MudConstitutiveParams, UnresolvedAssumptions

PHASE_NONE = 0
PHASE_PUSH = 1
PHASE_RETRACT = 2


def exp1m_neg(x: Tensor) -> Tensor:
    """Compute E(x) = 1 - exp(-x) accurately for small x >= 0."""
    return -torch.expm1(-x)


def stable_conv_kernel(a: Tensor, b: Tensor, h: Tensor) -> Tensor:
    """Compute K(a, b, h) = int_0^h exp(-b*(h-t) - a*t) dt without overflow or cancellation."""
    diff = torch.abs(a - b)
    dh = diff * h
    # Threshold chosen by precision: 1e-12 matches CPU float64 core.py; 1e-4 avoids float32 cancellation.
    thresh = 1e-12 if a.dtype == torch.float64 else 1e-4
    small = dh < thresh
    avg = 0.5 * (a + b)
    k_small = h * torch.exp(-avg * h) * (1.0 + (dh * dh) / 24.0)
    m = torch.minimum(a, b)
    safe_diff = torch.where(small, torch.ones_like(diff), diff)
    k_general = torch.exp(-m * h) * exp1m_neg(dh) / safe_diff
    k_out = torch.where(small, k_small, k_general)
    return torch.where(h == 0.0, torch.zeros_like(k_out), k_out)


def gate_H(r: Tensor, nu: float) -> Tensor:
    """Retraction gate H_nu(r) = 0.5 * (1 - tanh(r / nu))."""
    return 0.5 * (1.0 - torch.tanh(r / nu))


def seal_phi(gamma: Tensor, gamma0: Tensor, eps: float) -> Tensor:
    """Sealing state phi_eps(gamma) = 0.5 * (1 - tanh((gamma - gamma0) / eps))."""
    return 0.5 * (1.0 - torch.tanh((gamma - gamma0) / eps))


def step_thixotropy(
    xi0: Tensor,
    q0: Tensor,
    r: Tensor,
    h: Tensor,
    ka: float,
    kr: float,
    lam: float,
    eta_m: float,
) -> Tuple[Tensor, Tensor]:
    """Exact joint update of (xi, q) over a constant-rate step h >= 0."""
    a = ka + kr * torch.abs(r)
    b = torch.full_like(a, 1.0 / lam)
    X = ka / a
    xi1 = X + (xi0 - X) * torch.exp(-a * h)
    K = stable_conv_kernel(a, b, h)
    q1 = torch.exp(-b * h) * q0 + eta_m * r * (X * exp1m_neg(b * h) + b * (xi0 - X) * K)
    return xi1, q1


def step_suction(
    s0: Tensor,
    gamma_mid: Tensor,
    gamma0: Tensor,
    h: Tensor,
    tau_build: float,
    tau_leak: float,
    eps: float,
    sigma_Y: float,
) -> Tensor:
    """Exponential midpoint update of suction stress s over step h."""
    phi = seal_phi(gamma_mid, gamma0, eps)
    A = phi / tau_build + (1.0 - phi) / tau_leak
    B = -phi * sigma_Y / tau_build
    s1 = s0 + exp1m_neg(A * h) * (B / A - s0)
    if sigma_Y == 0.0:
        s1 = torch.where(s0 == 0.0, torch.zeros_like(s1), s1)
    return s1


@dataclass
class BatchedChannelOutput:
    sigma_b: Tensor
    sigma_th: Tensor
    sigma_s_raw: Tensor
    sigma_s_gated: Tensor
    sigma_tot: Tensor
    xi: Tensor
    q: Tensor
    s: Tensor
    in_contact: Tensor
    suction_active: Tensor
    gamma0: Tensor
    # Event masks & pre-release left-limit stress for exact parity diagnostics
    contact_entered: Tensor
    reversal_triggered: Tensor
    released: Tensor
    left_sigma_tot: Tensor


class BatchedScalarMudChannel:
    """Vectorized PyTorch D4-A scalar mud channel supporting arbitrary batch shape and partial reset."""

    def __init__(
        self,
        batch_shape: Tuple[int, ...],
        params: MudConstitutiveParams,
        assumptions: UnresolvedAssumptions = UnresolvedAssumptions(),
        sigma_Y_mode: str = "table",
        vel_tol: float = 1e-12,
        depth_tol: float = 1e-12,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float64,
    ):
        self.batch_shape = tuple(int(s) for s in batch_shape)
        self.params = params
        self.assumptions = assumptions
        self.sigma_Y_mode = sigma_Y_mode
        self.sigma_Y = float(params.resolve_sigma_Y(sigma_Y_mode))
        self.ka = 1.0 / float(assumptions.Tr)
        self.kr = 1.0 / (float(assumptions.Tr) * float(params.gdot_c))
        self.vel_tol = float(vel_tol)
        self.depth_tol = float(depth_tol)
        self.device = torch.device(device)
        self.dtype = dtype

        self.in_contact = torch.zeros(self.batch_shape, dtype=torch.bool, device=self.device)
        self.xi = torch.ones(self.batch_shape, dtype=self.dtype, device=self.device)
        self.q = torch.zeros(self.batch_shape, dtype=self.dtype, device=self.device)
        self.s = torch.zeros(self.batch_shape, dtype=self.dtype, device=self.device)
        self.suction_active = torch.zeros(self.batch_shape, dtype=torch.bool, device=self.device)
        self.gamma0 = torch.zeros(self.batch_shape, dtype=self.dtype, device=self.device)
        self.last_phase = torch.zeros(self.batch_shape, dtype=torch.int8, device=self.device)

    def reset(self, env_ids: Optional[Union[Tensor, Sequence[int]]] = None) -> None:
        """Reset all channels (env_ids=None) or only leading-dim indices specified by env_ids."""
        if env_ids is None:
            self.in_contact.zero_()
            self.xi.fill_(1.0)
            self.q.zero_()
            self.s.zero_()
            self.suction_active.zero_()
            self.gamma0.zero_()
            self.last_phase.zero_()
            return

        if not isinstance(env_ids, Tensor):
            idx = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        else:
            idx = env_ids.to(device=self.device)
        if idx.numel() == 0:
            return

        self.in_contact[idx] = False
        self.xi[idx] = 1.0
        self.q[idx] = 0.0
        self.s[idx] = 0.0
        self.suction_active[idx] = False
        self.gamma0[idx] = 0.0
        self.last_phase[idx] = PHASE_NONE

    def _eval_stress(
        self,
        d: Tensor,
        u: Tensor,
        q_val: Tensor,
        s_val: Tensor,
        in_contact: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        Lc = float(self.assumptions.Lc)
        gamma = torch.clamp_min(d / Lc, 0.0)
        r = u / Lc
        gamma_pos = gamma > 0.0
        safe_gamma = torch.where(gamma_pos, gamma, torch.ones_like(gamma))
        sigma_b = torch.where(
            gamma_pos,
            float(self.params.alpha) * torch.pow(safe_gamma, float(self.params.n)),
            torch.zeros_like(gamma),
        )
        sigma_th = q_val + float(self.params.eta_inf) * r
        H = gate_H(r, float(self.assumptions.nu))
        sigma_s_gated = H * s_val
        sigma_tot = sigma_b + sigma_th + sigma_s_gated

        zeros = torch.zeros_like(sigma_tot)
        sigma_b = torch.where(in_contact, sigma_b, zeros)
        sigma_th = torch.where(in_contact, sigma_th, zeros)
        sigma_s_raw = torch.where(in_contact, s_val, zeros)
        sigma_s_gated = torch.where(in_contact, sigma_s_gated, zeros)
        sigma_tot = torch.where(in_contact, sigma_tot, zeros)
        return sigma_b, sigma_th, sigma_s_raw, sigma_s_gated, sigma_tot

    def step(
        self,
        d0: Tensor,
        u0: Tensor,
        d1: Tensor,
        u1: Tensor,
        h: Union[float, Tensor],
        d_mid: Optional[Tensor] = None,
        u_mid: Optional[Tensor] = None,
        release_on_zero: bool = True,
    ) -> BatchedChannelOutput:
        """Advance all batched channels over [t0, t1] with exact D4-A linear d=0 splitting."""
        d0 = d0.to(device=self.device, dtype=self.dtype)
        u0 = u0.to(device=self.device, dtype=self.dtype)
        d1 = d1.to(device=self.device, dtype=self.dtype)
        u1 = u1.to(device=self.device, dtype=self.dtype)
        if isinstance(h, Tensor):
            h_t = h.to(device=self.device, dtype=self.dtype)
        else:
            if float(h) <= 0.0:
                raise ValueError(f"Step size h must be > 0, got {h}")
            h_t = torch.full(self.batch_shape, float(h), dtype=self.dtype, device=self.device)

        dm_in = 0.5 * (d0 + d1) if d_mid is None else d_mid.to(device=self.device, dtype=self.dtype)
        um_in = 0.5 * (u0 + u1) if u_mid is None else u_mid.to(device=self.device, dtype=self.dtype)

        zeros = torch.zeros(self.batch_shape, dtype=self.dtype, device=self.device)
        ones = torch.ones(self.batch_shape, dtype=self.dtype, device=self.device)
        dtol = self.depth_tol
        vtol = self.vel_tol

        # 4 mutually exclusive cases matching core.py::ScalarMudChannel.step
        case1_air = (d0 <= dtol) & (d1 <= dtol) & (dm_in <= dtol)
        case2_enter = (~case1_air) & (d0 < -dtol) & (d1 > dtol)
        case3_exit = (~case1_air) & (~case2_enter) & (d0 > dtol) & (d1 < -dtol)

        # Case 2: air -> mud linear crossing
        denom_enter = torch.where(case2_enter, d1 - d0, ones)
        frac_air = torch.where(case2_enter, -d0 / denom_enter, zeros)
        h_enter = (1.0 - frac_air) * h_t
        u_entry = u0 + frac_air * (u1 - u0)
        u_mid_enter = 0.5 * (u_entry + u1) if u_mid is None else um_in

        # Case 3: mud -> air linear crossing
        denom_exit = torch.where(case3_exit, d0 - d1, ones)
        frac_contact = torch.where(case3_exit, d0 / denom_exit, zeros)
        h_exit = frac_contact * h_t
        u_exit = u0 + frac_contact * (u1 - u0)
        u_mid_exit = 0.5 * (u0 + u_exit) if u_mid is None else um_in

        # Effective contact substep inputs (Cases 2, 3, 4)
        d0_eff = torch.where(case2_enter, zeros, torch.where(case3_exit, d0, torch.clamp_min(d0, 0.0)))
        u0_eff = torch.where(case2_enter, u_entry, u0)
        d1_eff = torch.where(case2_enter, d1, torch.where(case3_exit, zeros, torch.clamp_min(d1, 0.0)))
        u1_eff = torch.where(case3_exit, u_exit, u1)
        h_eff = torch.where(case2_enter, h_enter, torch.where(case3_exit, h_exit, h_t))
        d_mid_eff = torch.where(
            case2_enter, 0.5 * d1, torch.where(case3_exit, 0.5 * d0, torch.clamp_min(dm_in, 0.0))
        )
        u_mid_eff = torch.where(case2_enter, u_mid_enter, torch.where(case3_exit, u_mid_exit, um_in))
        rel_flag = case3_exit if not release_on_zero else torch.ones_like(case1_air)

        # Case 1 pre-release left-limit stress if previously in contact
        _, _, _, _, air_left_tot = self._eval_stress(zeros, u0, self.q, self.s, self.in_contact)
        air_released = case1_air & self.in_contact

        # Initialize fresh contact state for channels entering contact (~case1_air & ~in_contact)
        in_active_step = ~case1_air
        entering = in_active_step & (~self.in_contact)
        xi_start = torch.where(entering, ones, self.xi)
        q_start = torch.where(entering, zeros, self.q)
        s_start = torch.where(entering, zeros, self.s)
        suc_start = torch.where(entering, torch.zeros_like(self.suction_active), self.suction_active)
        g0_start_state = torch.where(entering, zeros, self.gamma0)
        phase_start = torch.where(
            entering, torch.full_like(self.last_phase, PHASE_NONE), self.last_phase
        )

        # Phase & reversal logic
        Lc = float(self.assumptions.Lc)
        r_mid = u_mid_eff / Lc
        gamma0_cand = torch.clamp_min(d0_eff / Lc, 0.0)
        gamma_mid = torch.clamp_min(d_mid_eff / Lc, 0.0)

        is_push = u_mid_eff > vtol
        is_retract = u_mid_eff < -vtol
        reversal = in_active_step & is_retract & (phase_start != PHASE_RETRACT)

        suc_now = suc_start | reversal
        g0_now = torch.where(reversal, gamma0_cand, g0_start_state)
        phase_now = torch.where(
            is_retract,
            torch.full_like(phase_start, PHASE_RETRACT),
            torch.where(is_push, torch.full_like(phase_start, PHASE_PUSH), phase_start),
        )

        # Thixotropy & suction exponential updates
        h_safe = torch.where(in_active_step, h_eff, zeros)
        xi_upd, q_upd = step_thixotropy(
            xi_start, q_start, r_mid, h_safe,
            self.ka, self.kr, float(self.params.lam), float(self.params.eta_m),
        )
        if self.sigma_Y_mode != "none":
            s_cand = step_suction(
                s_start, gamma_mid, g0_now, h_safe,
                float(self.params.tau_build), float(self.params.tau_leak),
                float(self.params.eps), self.sigma_Y,
            )
            s_upd = torch.where(suc_now, s_cand, zeros)
        else:
            s_upd = zeros

        # Evaluate left-limit stress at end of active contact substep
        sb_c, sth_c, ssraw_c, ssg_c, stot_c = self._eval_stress(
            d1_eff, u1_eff, q_upd, s_upd, in_active_step
        )

        # Release condition at end of contact substep (exact match to core.py line 228)
        contact_released = (
            in_active_step
            & rel_flag
            & (d1_eff <= dtol)
            & ((u1_eff <= vtol) | (d0_eff > dtol))
        )
        stay_in_contact = in_active_step & (~contact_released)

        # Update persistent states:
        #   - stay_in_contact -> updated states
        #   - contact_released or air_released -> reset to default (in_contact=False, xi=1, q=0, s=0, ...)
        #   - case1_air & ~prev_in_contact -> keep existing airborne states (already default)
        do_reset_state = contact_released | air_released
        self.in_contact = torch.where(stay_in_contact, torch.ones_like(self.in_contact), torch.where(do_reset_state, torch.zeros_like(self.in_contact), self.in_contact))
        self.xi = torch.where(stay_in_contact, xi_upd, torch.where(do_reset_state, ones, self.xi))
        self.q = torch.where(stay_in_contact, q_upd, torch.where(do_reset_state, zeros, self.q))
        self.s = torch.where(stay_in_contact, s_upd, torch.where(do_reset_state, zeros, self.s))
        self.suction_active = torch.where(
            stay_in_contact, suc_now, torch.where(do_reset_state, torch.zeros_like(self.suction_active), self.suction_active)
        )
        self.gamma0 = torch.where(stay_in_contact, g0_now, torch.where(do_reset_state, zeros, self.gamma0))
        self.last_phase = torch.where(
            stay_in_contact,
            phase_now,
            torch.where(do_reset_state, torch.full_like(self.last_phase, PHASE_NONE), self.last_phase),
        )

        # Final step outputs (zero when released or airborne)
        sigma_b = torch.where(stay_in_contact, sb_c, zeros)
        sigma_th = torch.where(stay_in_contact, sth_c, zeros)
        sigma_s_raw = torch.where(stay_in_contact, ssraw_c, zeros)
        sigma_s_gated = torch.where(stay_in_contact, ssg_c, zeros)
        sigma_tot = torch.where(stay_in_contact, stot_c, zeros)
        left_sigma_tot = torch.where(contact_released, stot_c, torch.where(air_released, air_left_tot, zeros))

        return BatchedChannelOutput(
            sigma_b=sigma_b,
            sigma_th=sigma_th,
            sigma_s_raw=sigma_s_raw,
            sigma_s_gated=sigma_s_gated,
            sigma_tot=sigma_tot,
            xi=self.xi,
            q=self.q,
            s=self.s,
            in_contact=self.in_contact,
            suction_active=self.suction_active,
            gamma0=self.gamma0,
            contact_entered=entering,
            reversal_triggered=reversal,
            released=contact_released | air_released,
            left_sigma_tot=left_sigma_tot,
        )
