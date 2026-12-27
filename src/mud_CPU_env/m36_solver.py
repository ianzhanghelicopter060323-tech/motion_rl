"""M3.6 standalone CPU float64 single-step whole-body semi-implicit linear viscous solver.

Solves the coupled generalized-velocity linear system at a frozen step-start configuration:
    (M + A_pd_extra + h * J^T C J) v1 = M v + h Q_other

where:
  - M          : (nv, nv) symmetric positive definite (SPD) generalized mass matrix [kg / kg*m^2]
  - v          : (nv,) step-start generalized velocity
  - h          : > 0 physics substep duration [s]
  - J          : (m, nv) patch velocity projection Jacobian along the chosen axis (frozen at step start)
  - c          : (m,) non-negative linear viscous damping coefficients [N*s/m] (includes patch area;
                 zero for airborne patches; C = diag(c))
  - Q_other    : (nv,) all non-viscous generalized forces assembled by caller (external loads, gravity/bias,
                 non-viscous mud bearing/thixotropy/suction, explicit part of PD)
  - A_pd_extra : optional (nv, nv) symmetric positive semidefinite matrix for extra LHS implicit PD terms
                 (e.g. h * C_pd + h^2 * K_pd in M3.5 C), applied without double-counting in Q_other.

Strict guarantees:
  - Pure CPU float64 Cholesky factorization (NO explicit matrix inversion, NO 0.6 kg scaling, NO force clipping).
  - Strictly rejects invalid shapes, non-finite inputs, negative damping, non-positive h, non-symmetric
    or non-SPD mass matrix M, and non-symmetric or indefinite A_pd_extra.
  - Responsibility boundary: computes ONLY the single-step coupled velocity update v1 and exact linear
    viscous forces/diagnostics; does NOT integrate positions q, update mud internal states (xi, q, s),
    or replace the host physics engine integrator.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class WholeBodyViscousResult:
    v1: np.ndarray                         # (nv,) next generalized velocity
    patch_vel_next: np.ndarray             # (m,) J @ v1
    patch_force_visc: np.ndarray           # (m,) -c * (J @ v1), force acting ON patches along J axis
    Q_visc: np.ndarray                     # (nv,) J^T @ patch_force_visc = -(J^T C J) v1
    Q_pd_implicit: np.ndarray              # (nv,) -(A_pd_extra @ v1) / h (zeros if A_pd_extra is None)
    linear_residual: np.ndarray            # (nv,) A v1 - rhs
    normalized_linear_residual: float      # ||A v1 - rhs||_2 / (||A||_F ||v1||_2 + ||rhs||_2 + 1e-15)
    momentum_residual: np.ndarray          # (nv,) M (v1 - v) - h (Q_other + Q_pd_implicit + Q_visc)
    momentum_residual_norm: float          # ||momentum_residual||_2
    viscous_dissipation_power_W: float     # -Q_visc @ v1 = sum(c * (J v1)^2) >= 0
    viscous_dissipation_energy_J: float    # h * viscous_dissipation_power_W >= 0
    kinetic_energy_start_J: float          # 0.5 * v^T M v
    kinetic_energy_end_J: float            # 0.5 * v1^T M v1
    delta_kinetic_energy_J: float          # kinetic_energy_end_J - kinetic_energy_start_J


def _validate_symmetric_matrix(name: str, mat: np.ndarray, nv: int, sym_tol: float = 1e-10) -> np.ndarray:
    if mat.ndim != 2 or mat.shape != (nv, nv):
        raise ValueError(f"{name} must have shape ({nv}, {nv}), got {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{name} contains non-finite values")
    scale = max(1.0, float(np.max(np.abs(mat))))
    asym = float(np.max(np.abs(mat - mat.T)))
    if asym > sym_tol * scale:
        raise ValueError(f"{name} is not symmetric: max |A - A^T| = {asym:.3e} > {sym_tol * scale:.3e}")
    return 0.5 * (mat + mat.T)


def solve_whole_body_viscous_step(
    M: np.ndarray,
    v: np.ndarray,
    h: float,
    J: np.ndarray,
    c: np.ndarray,
    Q_other: np.ndarray,
    A_pd_extra: Optional[np.ndarray] = None,
) -> WholeBodyViscousResult:
    """Solve one coupled whole-body semi-implicit linear viscous step in float64 via Cholesky."""
    if not isinstance(h, (int, float, np.floating, np.integer)) or isinstance(h, bool):
        raise ValueError(f"Step size h must be a real scalar, got {type(h).__name__}")
    h_f = float(h)
    if not math.isfinite(h_f) or h_f <= 0.0:
        raise ValueError(f"Step size h must be finite and > 0, got {h}")

    M_arr = np.asarray(M, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    J_arr = np.asarray(J, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    Q_arr = np.asarray(Q_other, dtype=np.float64)

    if v_arr.ndim != 1 or v_arr.shape[0] < 1:
        raise ValueError(f"v must be a non-empty 1D vector, got shape {v_arr.shape}")
    nv = int(v_arr.shape[0])

    if not np.all(np.isfinite(v_arr)):
        raise ValueError("v contains non-finite values")
    if Q_arr.ndim != 1 or Q_arr.shape != (nv,):
        raise ValueError(f"Q_other must have shape ({nv},), got {Q_arr.shape}")
    if not np.all(np.isfinite(Q_arr)):
        raise ValueError("Q_other contains non-finite values")

    M_sym = _validate_symmetric_matrix("M", M_arr, nv)
    try:
        np.linalg.cholesky(M_sym)
    except np.linalg.LinAlgError as exc:
        raise ValueError("M must be symmetric positive definite (SPD); Cholesky factorization failed") from exc

    if J_arr.ndim != 2 or J_arr.shape[1] != nv:
        raise ValueError(f"J must have shape (m, {nv}), got {J_arr.shape}")
    m = int(J_arr.shape[0])
    if not np.all(np.isfinite(J_arr)):
        raise ValueError("J contains non-finite values")

    if c_arr.ndim != 1 or c_arr.shape != (m,):
        raise ValueError(f"c must have shape ({m},), got {c_arr.shape}")
    if not np.all(np.isfinite(c_arr)):
        raise ValueError("c contains non-finite values")
    if m > 0 and float(np.min(c_arr)) < 0.0:
        raise ValueError(f"Damping coefficients c must be >= 0, got min(c)={float(np.min(c_arr)):.3e}")

    if A_pd_extra is not None:
        A_pd = _validate_symmetric_matrix("A_pd_extra", np.asarray(A_pd_extra, dtype=np.float64), nv)
        min_eig_pd = float(np.min(np.linalg.eigvalsh(A_pd)))
        if min_eig_pd < -1e-10 * max(1.0, float(np.max(np.abs(A_pd)))):
            raise ValueError(f"A_pd_extra must be positive semidefinite, got min eigenvalue {min_eig_pd:.3e}")
    else:
        A_pd = None

    # Assemble coupled SPD system A = M + A_pd_extra + h * J^T diag(c) J (no explicit inverse)
    with np.errstate(over="ignore", invalid="ignore"):
        if m > 0:
            D_visc = (J_arr.T * c_arr) @ J_arr
            D_visc = 0.5 * (D_visc + D_visc.T)
        else:
            D_visc = np.zeros((nv, nv), dtype=np.float64)

        if not np.all(np.isfinite(D_visc)):
            raise ValueError("Numerical overflow or non-finite values in viscous damping matrix J^T C J")

        A = M_sym + h_f * D_visc
        if A_pd is not None:
            A = A + A_pd
        A = 0.5 * (A + A.T)
        rhs = M_sym @ v_arr + h_f * Q_arr

    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(rhs)):
        raise ValueError("Numerical overflow or non-finite values in assembled linear system (A, rhs)")

    # Pure Cholesky solve: L L^T v1 = rhs
    try:
        L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Coupled LHS matrix A is not SPD; Cholesky factorization failed") from exc
    with np.errstate(over="ignore", invalid="ignore"):
        y = np.linalg.solve(L, rhs)
        v1 = np.linalg.solve(L.T, y)

        patch_vel_next = J_arr @ v1 if m > 0 else np.zeros(0, dtype=np.float64)
        patch_force_visc = -c_arr * patch_vel_next if m > 0 else np.zeros(0, dtype=np.float64)
        Q_visc = J_arr.T @ patch_force_visc if m > 0 else np.zeros(nv, dtype=np.float64)
        Q_pd_implicit = -(A_pd @ v1) / h_f if A_pd is not None else np.zeros(nv, dtype=np.float64)

        lin_res = A @ v1 - rhs
        norm_denom = float(np.linalg.norm(A, ord="fro") * np.linalg.norm(v1) + np.linalg.norm(rhs) + 1e-15)
        norm_lin_res = float(np.linalg.norm(lin_res) / norm_denom)

        mom_res = M_sym @ (v1 - v_arr) - h_f * (Q_arr + Q_pd_implicit + Q_visc)
        mom_res_norm = float(np.linalg.norm(mom_res))

        diss_power = float(np.sum(c_arr * (patch_vel_next ** 2))) if m > 0 else 0.0
        diss_energy = h_f * diss_power

        ke0 = 0.5 * float(v_arr @ (M_sym @ v_arr))
        ke1 = 0.5 * float(v1 @ (M_sym @ v1))

    if not (
        np.all(np.isfinite(v1))
        and np.all(np.isfinite(patch_vel_next))
        and np.all(np.isfinite(patch_force_visc))
        and np.all(np.isfinite(Q_visc))
        and np.all(np.isfinite(Q_pd_implicit))
        and np.all(np.isfinite(lin_res))
        and np.all(np.isfinite(mom_res))
        and math.isfinite(norm_lin_res)
        and math.isfinite(mom_res_norm)
        and math.isfinite(diss_power)
        and math.isfinite(diss_energy)
        and math.isfinite(ke0)
        and math.isfinite(ke1)
    ):
        raise ValueError("Numerical overflow or non-finite output detected in solve_whole_body_viscous_step")

    return WholeBodyViscousResult(
        v1=v1,
        patch_vel_next=patch_vel_next,
        patch_force_visc=patch_force_visc,
        Q_visc=Q_visc,
        Q_pd_implicit=Q_pd_implicit,
        linear_residual=lin_res,
        normalized_linear_residual=norm_lin_res,
        momentum_residual=mom_res,
        momentum_residual_norm=mom_res_norm,
        viscous_dissipation_power_W=diss_power,
        viscous_dissipation_energy_J=diss_energy,
        kinetic_energy_start_J=ke0,
        kinetic_energy_end_J=ke1,
        delta_kinetic_energy_J=ke1 - ke0,
    )
