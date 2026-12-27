"""M3.8 Part C: Exact Dimensionality Reduction (43D Direct -> 16D Woodbury -> <=6D Foot Rigid-Body / QR).

Solves the identical M3.6/M3.7 frozen single-step coupled linear viscous system:
    (A0 + h * J_z^T C J_z) v1 = A0 v_free
where:
    A0 = M + A_pd_extra  (nv x nv SPD, nv=43)
    J_z                  (16 x 43 world +z velocity Jacobian for 8L + 8R sole patches)
    c                    (16,) >= 0 linear viscous damping (0 when airborne)
    v_free               (43,) unconstrained step velocity from consistent predictor

Methods (ALL use Cholesky / solve; ZERO explicit matrix inversions):
  1. Direct43:
       A = A0 + h * J_z^T diag(c) J_z,  Cholesky(A) -> solve for v1.
  2. Woodbury16:
       B = diag(sqrt(h * c)) @ J_z  (16 x 43)   [handles c_i = 0 cleanly without division!]
       Y = A0^{-1} B^T  via Cholesky(A0)        (43 x 16)
       K16 = I_16 + B @ Y                       (16 x 16 SPD, eigvals >= 1 ALWAYS)
       z = K16^{-1} (B @ v_free)                (16,)
       v1 = v_free - Y @ z
  3. Foot6D_RigidBody (Physical <=6D exact factorization):
       For each foot f in {L, R}, patch p world z-velocity is exact rigid-body kinematics:
           v_{p,z} = v_{com,f,z} - dy_{f,p} * omega_{f,x} + dx_{f,p} * omega_{f,y}
       So J_z = blkdiag(E_L, E_R) @ J_6,  where E_f in R^{8x3}, J_6 in R^{6x43}.
       Then h J_z^T C J_z = J_6^T W_6 J_6,  W_6 = blkdiag(W_L, W_R), W_f = h E_f^T C_f E_f (3x3 PSD).
       Symmetric PSD square root via 3x3 eigh: W_f = U_f^T U_f (clamping tiny negative eps to 0),
       B_6 = blkdiag(U_L, U_R) @ J_6  (6 x 43),
       Y_6 = A0^{-1} B_6^T            (43 x 6),
       K_6 = I_6 + B_6 @ Y_6          (6 x 6 SPD, eigvals >= 1 ALWAYS),
       z_6 = K_6^{-1} (B_6 @ v_free),
       v1  = v_free - Y_6 @ z_6.
       Handles airborne, single-patch, collinear, single-foot, partial, dual-foot, tilted/rotated feet!
  4. AlgebraicQR6D (Pure algebraic thin-SVD/QR compression of B = sqrt(h C) J_z -> rank r <= 6):
       Compute SVD of B = U S V^T (16 x 43), keep singular values s_i > 1e-13 * s_max -> B_r = diag(s_r) V_r^T (r x 43),
       then Woodbury in r <= 6 dimensions. Works even without foot rigid-body metadata!
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from mud_CPU_env.exp_d_mujoco import DEFAULT_META_PATH, DEFAULT_XML_PATH
from mud_CPU_env.m36_mujoco_extract import build_sole_local_points, extract_g1_linearization
from mud_CPU_env.m37_coupling import _build_implicitfast_damping_diag
from mud_CPU_env.m37_experiments import _init_default_standing, _make_single_foot_eccentric_init
from mud_CPU_env.metrics import sanitize_json_value


def _cho_solve_np(L: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Solve (L L^T) X = B via two triangular solves (no explicit inverse)."""
    y = np.linalg.solve(L, B)
    return np.linalg.solve(L.T, y)


def extract_foot6d_factors(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    left_bid: int,
    right_bid: int,
    patch_pos_w: np.ndarray,
    foot_com_pos_w: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract exact physical rigid-body factors E_L, E_R (2, 8, 3) and J_6 (6, nv) at current MuJoCo state."""
    nv = int(model.nv)
    J_6 = np.zeros((6, nv), dtype=np.float64)
    E_2 = np.zeros((2, 8, 3), dtype=np.float64)
    jacp = np.zeros((3, nv), dtype=np.float64)
    jacr = np.zeros((3, nv), dtype=np.float64)

    for fi, bid in enumerate((left_bid, right_bid)):
        mujoco.mj_jacBodyCom(model, data, jacp, jacr, bid)
        # Rows: [v_com_z, omega_x, omega_y]
        J_6[fi * 3 + 0, :] = jacp[2, :]
        J_6[fi * 3 + 1, :] = jacr[0, :]
        J_6[fi * 3 + 2, :] = jacr[1, :]

        sl = slice(fi * 8, (fi + 1) * 8)
        arm = patch_pos_w[sl] - foot_com_pos_w[fi][None, :]  # (8, 3): [dx, dy, dz]
        # (omega x arm)_z = omega_x * dy - omega_y * dx -> wait!
        # Let's check cross product sign carefully:
        # (omega x arm)_z = omega_x * arm_y - omega_y * arm_x!
        E_2[fi, :, 0] = 1.0
        E_2[fi, :, 1] = arm[:, 1]
        E_2[fi, :, 2] = -arm[:, 0]
    return E_2, J_6


def solve_direct_43(
    A0: np.ndarray,
    J_z: np.ndarray,
    c: np.ndarray,
    h: float,
    v_free: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    t0 = time.perf_counter()
    D = (J_z.T * (h * c)) @ J_z
    A = A0 + 0.5 * (D + D.T)
    A = 0.5 * (A + A.T)
    rhs = A0 @ v_free
    t1 = time.perf_counter()
    L = np.linalg.cholesky(A)
    t2 = time.perf_counter()
    v1 = _cho_solve_np(L, rhs)
    t3 = time.perf_counter()
    return v1, {
        "assemble_us": (t1 - t0) * 1e6,
        "factor_us": (t2 - t1) * 1e6,
        "solve_us": (t3 - t2) * 1e6,
        "total_us": (t3 - t0) * 1e6,
    }


def solve_woodbury_16(
    A0: np.ndarray,
    J_z: np.ndarray,
    c: np.ndarray,
    h: float,
    v_free: np.ndarray,
    L0: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    t0 = time.perf_counter()
    s = np.sqrt(np.maximum(h * c, 0.0))
    B = s[:, None] * J_z  # (16, nv)
    t1 = time.perf_counter()
    L0_use = np.linalg.cholesky(A0) if L0 is None else L0
    t2 = time.perf_counter()
    Y = _cho_solve_np(L0_use, B.T)  # (nv, 16)
    K16 = np.eye(B.shape[0], dtype=np.float64) + B @ Y
    K16 = 0.5 * (K16 + K16.T)
    Lk = np.linalg.cholesky(K16)
    z = _cho_solve_np(Lk, B @ v_free)
    v1 = v_free - Y @ z
    t3 = time.perf_counter()
    return v1, {
        "assemble_us": (t1 - t0) * 1e6,
        "factor_us": (t2 - t1) * 1e6,
        "solve_us": (t3 - t2) * 1e6,
        "total_us": (t3 - t0) * 1e6,
    }


def solve_foot6d_rigid(
    A0: np.ndarray,
    E_2: np.ndarray,  # (2, 8, 3)
    J_6: np.ndarray,  # (6, nv)
    c: np.ndarray,    # (16,)
    h: float,
    v_free: np.ndarray,
    L0: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int, Dict[str, float]]:
    t0 = time.perf_counter()
    # Build 6x43 B_6 = blkdiag(U_L, U_R) @ J_6 using 3x3 symmetric eigendecomposition per foot
    B_rows: List[np.ndarray] = []
    for fi in range(2):
        cf = h * c[fi * 8 : (fi + 1) * 8]
        if float(np.max(cf)) <= 0.0:
            continue
        Ef = E_2[fi]  # (8, 3)
        Wf = (Ef.T * cf) @ Ef  # (3, 3) PSD
        Wf = 0.5 * (Wf + Wf.T)
        evals, evecs = np.linalg.eigh(Wf)
        tol = 1e-14 * max(1.0, float(np.max(evals)))
        keep = evals > tol
        if not np.any(keep):
            continue
        Uf = (np.sqrt(evals[keep])[:, None]) * evecs[:, keep].T  # (r_f, 3)
        B_rows.append(Uf @ J_6[fi * 3 : (fi + 1) * 3, :])
    t1 = time.perf_counter()

    if not B_rows:
        t2 = time.perf_counter()
        return v_free.copy(), 0, {
            "assemble_us": (t1 - t0) * 1e6,
            "factor_us": 0.0,
            "solve_us": (t2 - t1) * 1e6,
            "total_us": (t2 - t0) * 1e6,
        }

    B_r = np.vstack(B_rows)  # (r, nv), r <= 6
    rank_r = int(B_r.shape[0])
    L0_use = np.linalg.cholesky(A0) if L0 is None else L0
    t2 = time.perf_counter()
    Y = _cho_solve_np(L0_use, B_r.T)  # (nv, r)
    K_r = np.eye(rank_r, dtype=np.float64) + B_r @ Y
    K_r = 0.5 * (K_r + K_r.T)
    Lk = np.linalg.cholesky(K_r)
    z = _cho_solve_np(Lk, B_r @ v_free)
    v1 = v_free - Y @ z
    t3 = time.perf_counter()
    return v1, rank_r, {
        "assemble_us": (t1 - t0) * 1e6,
        "factor_us": (t2 - t1) * 1e6,
        "solve_us": (t3 - t2) * 1e6,
        "total_us": (t3 - t0) * 1e6,
    }


def solve_algebraic_svd_6d(
    A0: np.ndarray,
    J_z: np.ndarray,
    c: np.ndarray,
    h: float,
    v_free: np.ndarray,
    L0: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int, Dict[str, float]]:
    t0 = time.perf_counter()
    s = np.sqrt(np.maximum(h * c, 0.0))
    B = s[:, None] * J_z  # (16, nv)
    if float(np.max(np.abs(B))) == 0.0:
        t1 = time.perf_counter()
        return v_free.copy(), 0, {
            "assemble_us": (t1 - t0) * 1e6,
            "factor_us": 0.0,
            "solve_us": 0.0,
            "total_us": (t1 - t0) * 1e6,
        }
    _, sv, Vt = np.linalg.svd(B, full_matrices=False)
    tol = 1e-13 * float(sv[0])
    keep = sv > tol
    B_r = sv[keep, None] * Vt[keep, :]
    rank_r = int(B_r.shape[0])
    t1 = time.perf_counter()
    L0_use = np.linalg.cholesky(A0) if L0 is None else L0
    t2 = time.perf_counter()
    Y = _cho_solve_np(L0_use, B_r.T)
    K_r = np.eye(rank_r, dtype=np.float64) + B_r @ Y
    K_r = 0.5 * (K_r + K_r.T)
    Lk = np.linalg.cholesky(K_r)
    z = _cho_solve_np(Lk, B_r @ v_free)
    v1 = v_free - Y @ z
    t3 = time.perf_counter()
    return v1, rank_r, {
        "assemble_us": (t1 - t0) * 1e6,
        "factor_us": (t2 - t1) * 1e6,
        "solve_us": (t3 - t2) * 1e6,
        "total_us": (t3 - t0) * 1e6,
    }


def _evaluate_solution_metrics(
    A0: np.ndarray,
    J_z: np.ndarray,
    c: np.ndarray,
    h: float,
    v_free: np.ndarray,
    v1_ref: np.ndarray,
    v1_cand: np.ndarray,
) -> Dict[str, float]:
    D = (J_z.T * (h * c)) @ J_z
    A = A0 + 0.5 * (D + D.T)
    rhs = A0 @ v_free

    res = A @ v1_cand - rhs
    norm_res = float(np.linalg.norm(res) / (np.linalg.norm(A, "fro") * np.linalg.norm(v1_cand) + np.linalg.norm(rhs) + 1e-15))

    f_ref = -c * (J_z @ v1_ref)
    f_cand = -c * (J_z @ v1_cand)
    Q_ref = J_z.T @ f_ref
    Q_cand = J_z.T @ f_cand
    vw_ref = float(Q_ref @ v1_ref)
    vw_cand = float(Q_cand @ v1_cand)
    diss_ref = float(np.sum(c * ((J_z @ v1_ref) ** 2)))
    diss_cand = float(np.sum(c * ((J_z @ v1_cand) ** 2)))

    return {
        "v1_max_err": float(np.max(np.abs(v1_cand - v1_ref))),
        "v1_rel_err": float(np.linalg.norm(v1_cand - v1_ref) / max(np.linalg.norm(v1_ref), 1e-15)),
        "patch_f_max_err_N": float(np.max(np.abs(f_cand - f_ref))),
        "Q_visc_max_err": float(np.max(np.abs(Q_cand - Q_ref))),
        "virtual_work_abs_err": abs(vw_cand - vw_ref),
        "dissipation_abs_err_W": abs(diss_cand - diss_ref),
        "norm_lin_res": norm_res,
    }


def run_part_c_all(out_dir: Path, n_random_per_mode: int = 40) -> Dict[str, Any]:
    """Run Part C across 300+ states (real G1 morphologies + random contact modes + step sizes)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261226)
    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    data = mujoco.MjData(model)

    isaac_to_mj = np.asarray(meta["isaac_to_mj"], dtype=np.int64)
    lower_ids = np.asarray(meta["lower_limb_gain_ids_isaac"], dtype=np.int64)
    base_kp_isaac = np.asarray(meta["base_kp_isaac"], dtype=np.float64)
    base_kd_isaac = np.asarray(meta["base_kd_isaac"], dtype=np.float64)
    for i_isaac in lower_ids:
        i_mj = int(isaac_to_mj[int(i_isaac)])
        model.actuator_gainprm[i_mj, 0] = base_kp_isaac[int(i_isaac)]
        model.actuator_biasprm[i_mj, 1] = -base_kp_isaac[int(i_isaac)]
        model.actuator_biasprm[i_mj, 2] = -base_kd_isaac[int(i_isaac)]
    kd_dof = _build_implicitfast_damping_diag(model)

    # Collect diverse G1 morphologies & contact masks
    modes = [
        "airborne_zero",
        "single_patch_rank1",
        "collinear_2patch_rank2",
        "single_foot_left_rank3",
        "single_foot_right_rank3",
        "partial_both_feet_rank4_5",
        "dual_foot_full_rank6",
        "tilted_rotated_dual_rank6",
    ]
    dts_ms = [5.0, 1.25, 0.625, 0.15625]
    rows: List[Dict[str, Any]] = []
    max_E_J_factor_err = 0.0

    for mode in modes:
        for sample_idx in range(n_random_per_mode):
            dt_ms = dts_ms[sample_idx % len(dts_ms)]
            h = dt_ms * 1e-3

            # Set up real G1 configuration with random joint & base pose perturbations
            if mode == "single_foot_left_rank3":
                _make_single_foot_eccentric_init("left")(model, data, meta)
            elif mode == "single_foot_right_rank3":
                _make_single_foot_eccentric_init("right")(model, data, meta)
            else:
                pitch = float(rng.uniform(-0.35, 0.35)) if "tilted" in mode else float(rng.uniform(-0.12, 0.12))
                _init_default_standing(model, data, meta, pitch_rad=pitch)

            # Add random joint perturbations (keep quaternion valid)
            data.qpos[7:] += rng.normal(0.0, 0.15 if "tilted" in mode else 0.05, size=model.nq - 7)
            if "tilted" in mode:
                # Random yaw/roll/pitch perturbation on root quaternion
                axis = rng.normal(size=3)
                axis /= max(np.linalg.norm(axis), 1e-12)
                ang = float(rng.uniform(-0.4, 0.4))
                dq = np.array([math.cos(0.5 * ang), *(math.sin(0.5 * ang) * axis)], dtype=np.float64)
                q_new = np.zeros(4, dtype=np.float64)
                mujoco.mju_mulQuat(q_new, dq, data.qpos[3:7])
                data.qpos[3:7] = q_new / np.linalg.norm(q_new)

            data.qvel[:] = rng.normal(0.0, 1.5, size=model.nv)
            lin = extract_g1_linearization(model, data, mud_surface_z=0.0)
            E_2, J_6 = extract_foot6d_factors(
                model, data, lin.left_bid, lin.right_bid, lin.patch_pos_w, lin.foot_com_pos_w
            )

            # Verify exact geometric identity J_z == blkdiag(E_L, E_R) @ J_6
            J_recon = np.vstack([E_2[0] @ J_6[:3, :], E_2[1] @ J_6[3:, :]])
            max_E_J_factor_err = max(max_E_J_factor_err, float(np.max(np.abs(J_recon - lin.J_z))))

            # Construct contact mask c (16,) according to mode
            c_full = lin.c_patch_full
            c = np.zeros(16, dtype=np.float64)
            if mode == "airborne_zero":
                pass
            elif mode == "single_patch_rank1":
                c[int(rng.integers(0, 16))] = c_full
            elif mode == "collinear_2patch_rank2":
                # Two patches on left foot (same y -> collinear in x)
                c[0] = c_full
                c[2] = c_full
            elif mode == "single_foot_left_rank3":
                c[:8] = c_full
            elif mode == "single_foot_right_rank3":
                c[8:] = c_full
            elif mode == "partial_both_feet_rank4_5":
                # Left foot 3+ patches (rank 3), right foot 1 or 2 patches (rank 1-2) -> total rank 4-5
                c[:4] = c_full
                c[8] = c_full
                if sample_idx % 2 == 1:
                    c[10] = c_full
            else:
                c[:] = c_full

            A0 = lin.M + h * np.diag(kd_dof)
            A0 = 0.5 * (A0 + A0.T)
            v_free = lin.qvel + rng.normal(0.0, 0.5, size=model.nv)

            v_d43, t_d43 = solve_direct_43(A0, lin.J_z, c, h, v_free)
            v_w16, t_w16 = solve_woodbury_16(A0, lin.J_z, c, h, v_free)
            v_f6, r_f6, t_f6 = solve_foot6d_rigid(A0, E_2, J_6, c, h, v_free)
            v_s6, r_s6, t_s6 = solve_algebraic_svd_6d(A0, lin.J_z, c, h, v_free)

            # Also time Woodbury16 / Foot6D when L0 = chol(A0) is pre-factored (reused across PC iterations!)
            L0 = np.linalg.cholesky(A0)
            _, t_w16_reuse = solve_woodbury_16(A0, lin.J_z, c, h, v_free, L0=L0)
            _, _, t_f6_reuse = solve_foot6d_rigid(A0, E_2, J_6, c, h, v_free, L0=L0)

            m_d43 = _evaluate_solution_metrics(A0, lin.J_z, c, h, v_free, v_d43, v_d43)
            m_w16 = _evaluate_solution_metrics(A0, lin.J_z, c, h, v_free, v_d43, v_w16)
            m_f6 = _evaluate_solution_metrics(A0, lin.J_z, c, h, v_free, v_d43, v_f6)
            m_s6 = _evaluate_solution_metrics(A0, lin.J_z, c, h, v_free, v_d43, v_s6)

            rows.append(
                {
                    "mode": mode,
                    "sample_idx": sample_idx,
                    "dt_ms": dt_ms,
                    "n_active_patches": int(np.sum(c > 0)),
                    "rank_foot6d": r_f6,
                    "rank_svd6d": r_s6,
                    "d43_norm_res": m_d43["norm_lin_res"],
                    "w16_v1_max_err": m_w16["v1_max_err"],
                    "w16_f_max_err_N": m_w16["patch_f_max_err_N"],
                    "w16_Q_max_err": m_w16["Q_visc_max_err"],
                    "w16_vw_err": m_w16["virtual_work_abs_err"],
                    "w16_diss_err_W": m_w16["dissipation_abs_err_W"],
                    "w16_norm_res": m_w16["norm_lin_res"],
                    "f6_v1_max_err": m_f6["v1_max_err"],
                    "f6_f_max_err_N": m_f6["patch_f_max_err_N"],
                    "f6_Q_max_err": m_f6["Q_visc_max_err"],
                    "f6_vw_err": m_f6["virtual_work_abs_err"],
                    "f6_diss_err_W": m_f6["dissipation_abs_err_W"],
                    "f6_norm_res": m_f6["norm_lin_res"],
                    "s6_v1_max_err": m_s6["v1_max_err"],
                    "s6_f_max_err_N": m_s6["patch_f_max_err_N"],
                    "s6_norm_res": m_s6["norm_lin_res"],
                    "d43_total_us": t_d43["total_us"],
                    "d43_assemble_us": t_d43["assemble_us"],
                    "d43_factor_us": t_d43["factor_us"],
                    "d43_solve_us": t_d43["solve_us"],
                    "w16_total_us": t_w16["total_us"],
                    "w16_reuseL0_us": t_w16_reuse["total_us"],
                    "f6_total_us": t_f6["total_us"],
                    "f6_assemble_us": t_f6["assemble_us"],
                    "f6_factor_us": t_f6["factor_us"],
                    "f6_solve_us": t_f6["solve_us"],
                    "f6_reuseL0_us": t_f6_reuse["total_us"],
                    "s6_total_us": t_s6["total_us"],
                    "s6_assemble_us": t_s6["assemble_us"],
                }
            )

    csv_path = out_dir / "part_c_reduction_cases.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def _agg(key: str) -> Dict[str, float]:
        vals = np.array([float(r[key]) for r in rows], dtype=np.float64)
        return {
            "median": float(np.median(vals)),
            "p95": float(np.percentile(vals, 95)),
            "max": float(np.max(vals)),
        }

    summary = sanitize_json_value(
        {
            "n_cases": len(rows),
            "modes": modes,
            "max_exact_J_factorization_err": max_E_J_factor_err,
            "accuracy_summary": {
                "direct43_norm_res": _agg("d43_norm_res"),
                "woodbury16_norm_res": _agg("w16_norm_res"),
                "woodbury16_v1_max_err": _agg("w16_v1_max_err"),
                "woodbury16_f_max_err_N": _agg("w16_f_max_err_N"),
                "foot6d_norm_res": _agg("f6_norm_res"),
                "foot6d_v1_max_err": _agg("f6_v1_max_err"),
                "foot6d_f_max_err_N": _agg("f6_f_max_err_N"),
                "foot6d_Q_max_err": _agg("f6_Q_max_err"),
                "foot6d_vw_err": _agg("f6_vw_err"),
                "foot6d_diss_err_W": _agg("f6_diss_err_W"),
                "svd6d_norm_res": _agg("s6_norm_res"),
                "svd6d_v1_max_err": _agg("s6_v1_max_err"),
            },
            "timing_us_summary": {
                "direct43_total": _agg("d43_total_us"),
                "direct43_assemble": _agg("d43_assemble_us"),
                "direct43_factor": _agg("d43_factor_us"),
                "direct43_solve": _agg("d43_solve_us"),
                "woodbury16_total": _agg("w16_total_us"),
                "woodbury16_reuseL0": _agg("w16_reuseL0_us"),
                "foot6d_total": _agg("f6_total_us"),
                "foot6d_assemble": _agg("f6_assemble_us"),
                "foot6d_factor": _agg("f6_factor_us"),
                "foot6d_solve": _agg("f6_solve_us"),
                "foot6d_reuseL0": _agg("f6_reuseL0_us"),
                "svd6d_total": _agg("s6_total_us"),
                "svd6d_assemble_svd": _agg("s6_assemble_us"),
            },
            "all_below_1e9_residual": bool(
                _agg("d43_norm_res")["max"] < 1e-9
                and _agg("w16_norm_res")["max"] < 1e-9
                and _agg("f6_norm_res")["max"] < 1e-9
                and _agg("s6_norm_res")["max"] < 1e-9
            ),
            "csv_path": str(csv_path),
        }
    )
    (out_dir / "part_c_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary
