"""M3.8 Parts E & F: Batched PyTorch Tensor Solvers (CPU float64/float32 & Local CUDA).

Shared CPU/CUDA PyTorch tensor implementation (ZERO per-environment Python loops along batch dim B):
  1. batched_solve_direct_43:
       A = A0 + h * J_z^T diag(c) J_z    (B, 43, 43)
       rhs = A0 @ v_free                 (B, 43, 1)
       Cholesky via `torch.linalg.cholesky_ex` + `torch.cholesky_solve`
       Per-environment failure isolation via `info == 0` and finiteness checks!
  2. batched_solve_woodbury_16:
       S = sqrt(clamp(h * c, min=0))     (B, 16)
       B_mat = S[..., None] * J_z        (B, 16, 43)   [handles c_i == 0 & arbitrary masks!]
       L0, info0 = cholesky_ex(A0)       (B, 43, 43)
       Y = cholesky_solve(B_mat^T, L0)   (B, 43, 16)
       K16 = I_16 + B_mat @ Y            (B, 16, 16) SPD (eigvals >= 1 ALWAYS)
       Lk, info_k = cholesky_ex(K16)
       z = cholesky_solve(B_mat @ v_free, Lk)
       v1 = v_free - Y @ z
  3. batched_solve_foot6d_rigid:
       Physical <=6D exact rigid-body factorization per foot f in {0, 1}:
         E_2: (B, 2, 8, 3),  J_6: (B, 6, 43)
         W_f = h * E_f^T diag(c_f) E_f   (B, 2, 3, 3) symmetric PSD
         evals, evecs = torch.linalg.eigh(W_f)  (clamping evals >= 0)
         U_f = sqrt(evals_+) * evecs^T   (B, 2, 3, 3)
         B_6 = [U_0 @ J_6[:, :3, :], U_1 @ J_6[:, 3:, :]]  (B, 6, 43)
         Y_6 = cholesky_solve(B_6^T, L0) (B, 43, 6)
         K_6 = I_6 + B_6 @ Y_6           (B, 6, 6) SPD (eigvals >= 1 ALWAYS, even if rank < 6!)
         z_6 = cholesky_solve(B_6 @ v_free, Lk)
         v1 = v_free - Y_6 @ z_6

Features:
  - Heterogeneous per-environment contact masks (0..16 active patches per env).
  - Strict single-env failure isolation: a non-SPD / NaN / Inf env `k` sets `valid_mask[k] = False`,
    zeros/preserves safe fallback on env `k`, and NEVER corrupts any other environment!
  - Partial env reset (`BatchedMudSolverState.reset_envs(env_ids)`) and out-of-order / permuted indexing.
  - Strict output checks: finiteness, normalized linear residual, anomaly flag tensor.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import platform
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from mud_CPU_env.metrics import sanitize_json_value


@dataclass
class BatchedSolveOutput:
    v1: torch.Tensor                  # (B, nv)
    patch_vel_next: torch.Tensor      # (B, 16)
    patch_force_visc: torch.Tensor    # (B, 16)
    norm_lin_res: torch.Tensor        # (B,)
    valid_mask: torch.Tensor          # (B,) bool — False if env had non-SPD/NaN/Inf
    chol_info: torch.Tensor           # (B,) int32 — 0 if healthy


def _sanitize_batch_inputs(
    A0: torch.Tensor,
    v_free: torch.Tensor,
    c: torch.Tensor,
    extra_tensors: Sequence[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Check per-env finiteness and non-negative c, replacing bad envs with safe identity dummies."""
    B, nv, _ = A0.shape
    device, dtype = A0.device, A0.dtype
    ok = (
        torch.isfinite(A0).all(dim=(-2, -1))
        & torch.isfinite(v_free).all(dim=-1)
        & torch.isfinite(c).all(dim=-1)
        & (c >= 0.0).all(dim=-1)
    )
    for t in extra_tensors:
        ok = ok & torch.isfinite(t).reshape(B, -1).all(dim=-1)

    eye_nv = torch.eye(nv, device=device, dtype=dtype).unsqueeze(0)
    A0_safe = torch.where(ok[:, None, None], 0.5 * (A0 + A0.transpose(-1, -2)), eye_nv)
    v_safe = torch.where(ok[:, None], v_free, torch.zeros_like(v_free))
    c_safe = torch.where(ok[:, None], c, torch.zeros_like(c))
    return ok, A0_safe, v_safe, c_safe


def _compute_batch_residual(
    A0: torch.Tensor,
    J_z: torch.Tensor,
    c: torch.Tensor,
    h: float,
    v_free: torch.Tensor,
    v1: torch.Tensor,
) -> torch.Tensor:
    """Compute per-env normalized linear residual ||A v1 - rhs||_2 / (||A||_F ||v1||_2 + ||rhs||_2 + 1e-15)."""
    # Avoid forming A if possible? Here we form A for exact residual check in validation/tests.
    hc = h * c  # (B, 16)
    D = torch.bmm(J_z.transpose(-1, -2) * hc.unsqueeze(1), J_z)
    A = A0 + 0.5 * (D + D.transpose(-1, -2))
    rhs = torch.bmm(A0, v_free.unsqueeze(-1)).squeeze(-1)
    res = torch.bmm(A, v1.unsqueeze(-1)).squeeze(-1) - rhs
    num = torch.linalg.norm(res, dim=-1)
    a_fro = torch.linalg.norm(A, ord="fro", dim=(-2, -1))
    v_nrm = torch.linalg.norm(v1, dim=-1)
    r_nrm = torch.linalg.norm(rhs, dim=-1)
    return num / (a_fro * v_nrm + r_nrm + 1e-15)


def batched_solve_direct_43(
    A0: torch.Tensor,      # (B, nv, nv)
    J_z: torch.Tensor,     # (B, 16, nv)
    c: torch.Tensor,       # (B, 16)
    h: float,
    v_free: torch.Tensor,  # (B, nv)
    compute_residual: bool = True,
) -> BatchedSolveOutput:
    """Batched 43D direct Cholesky solve with per-env failure isolation."""
    B, nv, _ = A0.shape
    ok_in, A0_s, v_s, c_s = _sanitize_batch_inputs(A0, v_free, c, [J_z])
    J_s = torch.where(ok_in[:, None, None], J_z, torch.zeros_like(J_z))

    hc = h * c_s  # (B, 16)
    D = torch.bmm(J_s.transpose(-1, -2) * hc.unsqueeze(1), J_s)
    A = A0_s + 0.5 * (D + D.transpose(-1, -2))
    A = 0.5 * (A + A.transpose(-1, -2))
    rhs = torch.bmm(A0_s, v_s.unsqueeze(-1))  # (B, nv, 1)

    L, info = torch.linalg.cholesky_ex(A, check_errors=False)
    chol_ok = ok_in & (info == 0)
    eye_nv = torch.eye(nv, device=A0.device, dtype=A0.dtype).unsqueeze(0)
    L_safe = torch.where(chol_ok[:, None, None], L, eye_nv)
    v1_raw = torch.cholesky_solve(rhs, L_safe).squeeze(-1)
    valid = chol_ok & torch.isfinite(v1_raw).all(dim=-1)

    v1 = torch.where(valid[:, None], v1_raw, torch.zeros_like(v1_raw))
    pv = torch.bmm(J_s, v1.unsqueeze(-1)).squeeze(-1)
    fv = -c_s * pv
    pv = torch.where(valid[:, None], pv, torch.zeros_like(pv))
    fv = torch.where(valid[:, None], fv, torch.zeros_like(fv))

    if compute_residual:
        nres = _compute_batch_residual(A0_s, J_s, c_s, h, v_s, v1)
        nres = torch.where(valid, nres, torch.full_like(nres, float("inf")))
    else:
        nres = torch.zeros(B, device=A0.device, dtype=A0.dtype)

    return BatchedSolveOutput(v1=v1, patch_vel_next=pv, patch_force_visc=fv, norm_lin_res=nres, valid_mask=valid, chol_info=info)


def batched_solve_woodbury_16(
    A0: torch.Tensor,      # (B, nv, nv)
    J_z: torch.Tensor,     # (B, 16, nv)
    c: torch.Tensor,       # (B, 16)
    h: float,
    v_free: torch.Tensor,  # (B, nv)
    compute_residual: bool = True,
) -> BatchedSolveOutput:
    """Batched 16D Woodbury solve with zero division by c_i and per-env failure isolation."""
    B, nv, _ = A0.shape
    m = J_z.shape[1]
    ok_in, A0_s, v_s, c_s = _sanitize_batch_inputs(A0, v_free, c, [J_z])
    J_s = torch.where(ok_in[:, None, None], J_z, torch.zeros_like(J_z))

    s = torch.sqrt(torch.clamp(h * c_s, min=0.0))  # (B, 16)
    B_mat = s.unsqueeze(-1) * J_s                  # (B, 16, nv)

    L0, info0 = torch.linalg.cholesky_ex(A0_s, check_errors=False)
    ok0 = ok_in & (info0 == 0)
    eye_nv = torch.eye(nv, device=A0.device, dtype=A0.dtype).unsqueeze(0)
    L0_safe = torch.where(ok0[:, None, None], L0, eye_nv)

    Y = torch.cholesky_solve(B_mat.transpose(-1, -2), L0_safe)  # (B, nv, 16)
    eye_m = torch.eye(m, device=A0.device, dtype=A0.dtype).unsqueeze(0)
    K = eye_m + torch.bmm(B_mat, Y)
    K = 0.5 * (K + K.transpose(-1, -2))
    Lk, info_k = torch.linalg.cholesky_ex(K, check_errors=False)
    ok_all = ok0 & (info_k == 0)
    Lk_safe = torch.where(ok_all[:, None, None], Lk, eye_m)

    Bv = torch.bmm(B_mat, v_s.unsqueeze(-1))  # (B, 16, 1)
    z = torch.cholesky_solve(Bv, Lk_safe)     # (B, 16, 1)
    v1_raw = v_s - torch.bmm(Y, z).squeeze(-1)
    valid = ok_all & torch.isfinite(v1_raw).all(dim=-1)

    v1 = torch.where(valid[:, None], v1_raw, torch.zeros_like(v1_raw))
    pv = torch.bmm(J_s, v1.unsqueeze(-1)).squeeze(-1)
    fv = -c_s * pv
    pv = torch.where(valid[:, None], pv, torch.zeros_like(pv))
    fv = torch.where(valid[:, None], fv, torch.zeros_like(fv))

    if compute_residual:
        nres = _compute_batch_residual(A0_s, J_s, c_s, h, v_s, v1)
        nres = torch.where(valid, nres, torch.full_like(nres, float("inf")))
    else:
        nres = torch.zeros(B, device=A0.device, dtype=A0.dtype)

    info_out = torch.where(info0 != 0, info0, info_k)
    return BatchedSolveOutput(v1=v1, patch_vel_next=pv, patch_force_visc=fv, norm_lin_res=nres, valid_mask=valid, chol_info=info_out)


def batched_solve_foot6d_rigid(
    A0: torch.Tensor,      # (B, nv, nv)
    E_2: torch.Tensor,     # (B, 2, 8, 3)
    J_6: torch.Tensor,     # (B, 6, nv)
    c: torch.Tensor,       # (B, 16)
    h: float,
    v_free: torch.Tensor,  # (B, nv)
    J_z_opt: Optional[torch.Tensor] = None,
    compute_residual: bool = True,
) -> BatchedSolveOutput:
    """Batched <=6D physical foot rigid-body Woodbury solve (handles rank deficiency & airborne seamlessly)."""
    B, nv, _ = A0.shape
    ok_in, A0_s, v_s, c_s = _sanitize_batch_inputs(A0, v_free, c, [E_2, J_6])
    E_s = torch.where(ok_in[:, None, None, None], E_2, torch.zeros_like(E_2))
    J6_s = torch.where(ok_in[:, None, None], J_6, torch.zeros_like(J_6))

    # W_f = h * E_f^T diag(c_f) E_f  -> (B, 2, 3, 3)
    hc_2 = (h * c_s).reshape(B, 2, 8)  # (B, 2, 8)
    W = torch.matmul(E_s.transpose(-1, -2) * hc_2.unsqueeze(-2), E_s)  # (B, 2, 3, 3)
    W = 0.5 * (W + W.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(W)  # (B, 2, 3), (B, 2, 3, 3)
    sqrt_ev = torch.sqrt(torch.clamp(evals, min=0.0))  # (B, 2, 3)
    U = sqrt_ev.unsqueeze(-1) * evecs.transpose(-1, -2)  # (B, 2, 3, 3)

    # B_6 = [U_0 @ J_6[:, :3, :], U_1 @ J_6[:, 3:, :]] -> (B, 6, nv)
    J6_split = J6_s.reshape(B, 2, 3, nv)
    B6 = torch.matmul(U, J6_split).reshape(B, 6, nv)

    L0, info0 = torch.linalg.cholesky_ex(A0_s, check_errors=False)
    ok0 = ok_in & (info0 == 0)
    eye_nv = torch.eye(nv, device=A0.device, dtype=A0.dtype).unsqueeze(0)
    L0_safe = torch.where(ok0[:, None, None], L0, eye_nv)

    Y6 = torch.cholesky_solve(B6.transpose(-1, -2), L0_safe)  # (B, nv, 6)
    eye_6 = torch.eye(6, device=A0.device, dtype=A0.dtype).unsqueeze(0)
    K6 = eye_6 + torch.bmm(B6, Y6)
    K6 = 0.5 * (K6 + K6.transpose(-1, -2))
    Lk, info_k = torch.linalg.cholesky_ex(K6, check_errors=False)
    ok_all = ok0 & (info_k == 0)
    Lk_safe = torch.where(ok_all[:, None, None], Lk, eye_6)

    z6 = torch.cholesky_solve(torch.bmm(B6, v_s.unsqueeze(-1)), Lk_safe)
    v1_raw = v_s - torch.bmm(Y6, z6).squeeze(-1)
    valid = ok_all & torch.isfinite(v1_raw).all(dim=-1)

    v1 = torch.where(valid[:, None], v1_raw, torch.zeros_like(v1_raw))
    # Patch velocities via exact rigid-body mapping: pv_f = E_f @ (J_6_f @ v1)
    v_foot6 = torch.bmm(J6_s, v1.unsqueeze(-1)).reshape(B, 2, 3, 1)
    pv = torch.matmul(E_s, v_foot6).reshape(B, 16)
    fv = -c_s * pv
    pv = torch.where(valid[:, None], pv, torch.zeros_like(pv))
    fv = torch.where(valid[:, None], fv, torch.zeros_like(fv))

    if compute_residual:
        if J_z_opt is not None:
            Jz_use = torch.where(ok_in[:, None, None], J_z_opt, torch.zeros_like(J_z_opt))
        else:
            Jz_use = torch.matmul(E_s, J6_split).reshape(B, 16, nv)
        nres = _compute_batch_residual(A0_s, Jz_use, c_s, h, v_s, v1)
        nres = torch.where(valid, nres, torch.full_like(nres, float("inf")))
    else:
        nres = torch.zeros(B, device=A0.device, dtype=A0.dtype)

    info_out = torch.where(info0 != 0, info0, info_k)
    return BatchedSolveOutput(v1=v1, patch_vel_next=pv, patch_force_visc=fv, norm_lin_res=nres, valid_mask=valid, chol_info=info_out)


class BatchedMudSolverState:
    """Stateful batched workspace supporting partial reset, out-of-order indexing, and failure isolation."""

    def __init__(self, num_envs: int, nv: int = 43, device: str = "cpu", dtype: torch.dtype = torch.float64):
        self.num_envs = int(num_envs)
        self.nv = int(nv)
        self.device = torch.device(device)
        self.dtype = dtype
        self.step_count = torch.zeros(num_envs, dtype=torch.int64, device=self.device)
        self.last_valid = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self.last_v1 = torch.zeros((num_envs, nv), dtype=dtype, device=self.device)
        self.last_fv = torch.zeros((num_envs, 16), dtype=dtype, device=self.device)

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        idx = env_ids.to(device=self.device, dtype=torch.int64)
        self.step_count[idx] = 0
        self.last_valid[idx] = True
        self.last_v1[idx] = 0.0
        self.last_fv[idx] = 0.0

    def step_subset(
        self,
        env_ids: torch.Tensor,
        A0: torch.Tensor,
        E_2: torch.Tensor,
        J_6: torch.Tensor,
        c: torch.Tensor,
        h: float,
        v_free: torch.Tensor,
    ) -> BatchedSolveOutput:
        """Solve an arbitrary (possibly out-of-order) subset of environments without touching others."""
        idx = env_ids.to(device=self.device, dtype=torch.int64)
        out = batched_solve_foot6d_rigid(A0, E_2, J_6, c, h, v_free, compute_residual=True)
        self.step_count[idx] += 1
        self.last_valid[idx] = out.valid_mask
        self.last_v1[idx] = out.v1
        self.last_fv[idx] = out.patch_force_visc
        return out


# ---------------------------------------------------------------------------
# Synthetic Realistic Batch Generator (built from real MuJoCo G1 templates!)
# ---------------------------------------------------------------------------
def build_realistic_g1_batch_tensors(
    B: int,
    seed: int = 20261226,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
    cond_scales: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Build a realistic B-env batch of (A0, J_z, E_2, J_6, c, v_free) from real G1 MuJoCo extractions."""
    import mujoco
    from mud_CPU_env.exp_d_mujoco import DEFAULT_META_PATH, DEFAULT_XML_PATH
    from mud_CPU_env.m36_mujoco_extract import extract_g1_linearization
    from mud_CPU_env.m37_coupling import _build_implicitfast_damping_diag
    from mud_CPU_env.m37_experiments import _init_default_standing, _make_single_foot_eccentric_init
    from mud_CPU_env.m38_part_c import extract_foot6d_factors

    rng = np.random.default_rng(seed)
    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    data = mujoco.MjData(model)
    isaac_to_mj = np.asarray(meta["isaac_to_mj"], dtype=np.int64)
    lower_ids = np.asarray(meta["lower_limb_gain_ids_isaac"], dtype=np.int64)
    base_kp = np.asarray(meta["base_kp_isaac"], dtype=np.float64)
    base_kd = np.asarray(meta["base_kd_isaac"], dtype=np.float64)
    for i_isaac in lower_ids:
        i_mj = int(isaac_to_mj[int(i_isaac)])
        model.actuator_gainprm[i_mj, 0] = base_kp[int(i_isaac)]
        model.actuator_biasprm[i_mj, 1] = -base_kp[int(i_isaac)]
        model.actuator_biasprm[i_mj, 2] = -base_kd[int(i_isaac)]
    kd_dof = _build_implicitfast_damping_diag(model)

    # Extract 16 diverse real G1 base templates (fast!) and tile/perturb across B envs
    n_tpl = min(16, max(4, B))
    A0_tpl, Jz_tpl, E2_tpl, J6_tpl, c_tpl, vf_tpl = [], [], [], [], [], []
    h = 0.625e-3
    for i in range(n_tpl):
        if i % 4 == 1:
            _make_single_foot_eccentric_init("left")(model, data, meta)
        elif i % 4 == 2:
            _make_single_foot_eccentric_init("right")(model, data, meta)
        else:
            _init_default_standing(model, data, meta, pitch_rad=float(rng.uniform(-0.2, 0.2)))
        data.qpos[7:] += rng.normal(0.0, 0.08, size=model.nq - 7)
        data.qvel[:] = rng.normal(0.0, 1.2, size=model.nv)
        lin = extract_g1_linearization(model, data, mud_surface_z=0.0)
        E_2, J_6 = extract_foot6d_factors(model, data, lin.left_bid, lin.right_bid, lin.patch_pos_w, lin.foot_com_pos_w)
        A0 = 0.5 * ((lin.M + h * np.diag(kd_dof)) + (lin.M + h * np.diag(kd_dof)).T)
        A0_tpl.append(A0)
        Jz_tpl.append(lin.J_z)
        E2_tpl.append(E_2)
        J6_tpl.append(J_6)
        c_tpl.append(lin.c_patch_full)
        vf_tpl.append(lin.qvel + rng.normal(0.0, 0.5, size=model.nv))

    c_full = float(c_tpl[0])
    idx = np.arange(B) % n_tpl
    A0_np = np.stack([A0_tpl[k] for k in idx], axis=0)
    Jz_np = np.stack([Jz_tpl[k] for k in idx], axis=0)
    E2_np = np.stack([E2_tpl[k] for k in idx], axis=0)
    J6_np = np.stack([J6_tpl[k] for k in idx], axis=0)
    vf_np = np.stack([vf_tpl[k] for k in idx], axis=0) + rng.normal(0.0, 0.1, size=(B, 43))

    # Diverse heterogeneous contact masks across batch
    c_np = np.zeros((B, 16), dtype=np.float64)
    modes = []
    for b in range(B):
        m_id = b % 6
        if m_id == 0:
            modes.append("airborne")
        elif m_id == 1:
            c_np[b, b % 16] = c_full
            modes.append("single_patch")
        elif m_id == 2:
            c_np[b, :8] = c_full
            modes.append("single_foot_L")
        elif m_id == 3:
            c_np[b, 8:] = c_full
            modes.append("single_foot_R")
        elif m_id == 4:
            c_np[b, :5] = c_full
            c_np[b, 8:11] = c_full
            modes.append("partial_dual")
        else:
            c_np[b, :] = c_full
            modes.append("full_dual")

    if cond_scales is not None:
        for b in range(B):
            sc = float(cond_scales[b % len(cond_scales)])
            c_np[b, :] *= sc

    return {
        "A0": torch.tensor(A0_np, dtype=dtype, device=device),
        "J_z": torch.tensor(Jz_np, dtype=dtype, device=device),
        "E_2": torch.tensor(E2_np, dtype=dtype, device=device),
        "J_6": torch.tensor(J6_np, dtype=dtype, device=device),
        "c": torch.tensor(c_np, dtype=dtype, device=device),
        "v_free": torch.tensor(vf_np, dtype=dtype, device=device),
        "h": h,
        "modes": modes,
        "A0_np": A0_np,
        "Jz_np": Jz_np,
        "E2_np": E2_np,
        "J6_np": J6_np,
        "c_np": c_np,
        "vf_np": vf_np,
    }


# ---------------------------------------------------------------------------
# Part E: CPU float64 & float32 Accuracy vs Scalar float64 Reference
# ---------------------------------------------------------------------------
def run_part_e_cpu_accuracy(out_dir: Path, n_cases: int = 192) -> Dict[str, Any]:
    """Evaluate batched CPU float64 & float32 (Direct43, Woodbury16, Foot6D) vs scalar float64 M3.6."""
    from mud_CPU_env.m38_part_c import solve_direct_43

    out_dir.mkdir(parents=True, exist_ok=True)
    # Sweep stiffness / condition number multipliers: 1x (W25), 10x, 100x, 1000x
    cond_scales = [1.0, 10.0, 100.0, 1000.0]
    batch64 = build_realistic_g1_batch_tensors(n_cases, seed=20261226, dtype=torch.float64, device="cpu", cond_scales=cond_scales)
    h = batch64["h"]

    # Save base 16-env template so isolated CUDA venv (without mujoco) can benchmark exact same real G1 tensors!
    torch.save(
        {
            "A0": batch64["A0"][:16].cpu(),
            "J_z": batch64["J_z"][:16].cpu(),
            "E_2": batch64["E_2"][:16].cpu(),
            "J_6": batch64["J_6"][:16].cpu(),
            "c": batch64["c"][:16].cpu(),
            "v_free": batch64["v_free"][:16].cpu(),
            "h": h,
        },
        out_dir / "part_ef_base16_template.pt",
    )

    # Scalar float64 reference via M3.6/Part C direct Cholesky
    v1_ref_np = np.zeros((n_cases, 43), dtype=np.float64)
    fv_ref_np = np.zeros((n_cases, 16), dtype=np.float64)
    cond_A_np = np.zeros(n_cases, dtype=np.float64)
    for i in range(n_cases):
        A0_i, Jz_i, c_i, vf_i = batch64["A0_np"][i], batch64["Jz_np"][i], batch64["c_np"][i], batch64["vf_np"][i]
        v1_i, _ = solve_direct_43(A0_i, Jz_i, c_i, h, vf_i)
        v1_ref_np[i] = v1_i
        fv_ref_np[i] = -c_i * (Jz_i @ v1_i)
        D_i = (Jz_i.T * (h * c_i)) @ Jz_i
        cond_A_np[i] = float(np.linalg.cond(A0_i + 0.5 * (D_i + D_i.T)))

    # Save full 192-case CPU float64 reference so isolated CUDA venv can verify CUDA fp32/fp64 accuracy & isolation!
    torch.save(
        {
            "A0": batch64["A0"].cpu(),
            "J_z": batch64["J_z"].cpu(),
            "E_2": batch64["E_2"].cpu(),
            "J_6": batch64["J_6"].cpu(),
            "c": batch64["c"].cpu(),
            "v_free": batch64["v_free"].cpu(),
            "h": h,
            "modes": batch64["modes"],
            "cond_scales": cond_scales,
            "cond_A_np": cond_A_np,
            "v1_ref_np": v1_ref_np,
            "fv_ref_np": fv_ref_np,
        },
        out_dir / "part_e_ref192.pt",
    )

    rows: List[Dict[str, Any]] = []
    summary_by_cfg: Dict[str, Any] = {}

    for dtype_name, dt in (("float64", torch.float64), ("float32", torch.float32)):
        A0_t = batch64["A0"].to(dt)
        Jz_t = batch64["J_z"].to(dt)
        E2_t = batch64["E_2"].to(dt)
        J6_t = batch64["J_6"].to(dt)
        c_t = batch64["c"].to(dt)
        vf_t = batch64["v_free"].to(dt)

        for solver_name, out in (
            ("direct43", batched_solve_direct_43(A0_t, Jz_t, c_t, h, vf_t, compute_residual=True)),
            ("woodbury16", batched_solve_woodbury_16(A0_t, Jz_t, c_t, h, vf_t, compute_residual=True)),
            ("foot6d", batched_solve_foot6d_rigid(A0_t, E2_t, J6_t, c_t, h, vf_t, J_z_opt=Jz_t, compute_residual=True)),
        ):
            v1_got = out.v1.to(torch.float64).numpy()
            fv_got = out.patch_force_visc.to(torch.float64).numpy()
            # Compute TRUE float64 normalized residual of the returned solution (so float32 isn't masked!)
            true_res = _compute_batch_residual(
                batch64["A0"], batch64["J_z"], batch64["c"], h, batch64["v_free"], out.v1.to(torch.float64)
            ).numpy()
            v_err = np.max(np.abs(v1_got - v1_ref_np), axis=-1)
            v_rel = np.linalg.norm(v1_got - v1_ref_np, axis=-1) / np.maximum(np.linalg.norm(v1_ref_np, axis=-1), 1e-15)
            f_err = np.max(np.abs(fv_got - fv_ref_np), axis=-1)
            valid_np = out.valid_mask.numpy()

            # Nominal W25 (scale==1.0) vs high-stiffness (scale>1.0)
            w25_mask = np.array([(i % len(cond_scales)) == 0 for i in range(n_cases)], dtype=bool)
            worst_idx = int(np.argmax(v_err))
            key = f"{dtype_name}_{solver_name}"
            summary_by_cfg[key] = {
                "dtype": dtype_name,
                "solver": solver_name,
                "n_valid": int(np.sum(valid_np)),
                "n_total": n_cases,
                "all_cond_v1_err_median": float(np.median(v_err)),
                "all_cond_v1_err_p95": float(np.percentile(v_err, 95)),
                "all_cond_v1_err_max": float(np.max(v_err)),
                "all_cond_f_err_max_N": float(np.max(f_err)),
                "all_cond_true_res_p95": float(np.percentile(true_res, 95)),
                "all_cond_true_res_max": float(np.max(true_res)),
                "w25_only_v1_err_p95": float(np.percentile(v_err[w25_mask], 95)),
                "w25_only_v1_err_max": float(np.max(v_err[w25_mask])),
                "w25_only_f_err_max_N": float(np.max(f_err[w25_mask])),
                "w25_only_true_res_max": float(np.max(true_res[w25_mask])),
                "worst_case": {
                    "idx": worst_idx,
                    "mode": batch64["modes"][worst_idx],
                    "cond_scale": cond_scales[worst_idx % len(cond_scales)],
                    "cond_A": float(cond_A_np[worst_idx]),
                    "v1_max_err": float(v_err[worst_idx]),
                    "v1_rel_err": float(v_rel[worst_idx]),
                    "f_max_err_N": float(f_err[worst_idx]),
                    "true_norm_res": float(true_res[worst_idx]),
                    "valid": bool(valid_np[worst_idx]),
                },
            }
            for i in range(n_cases):
                rows.append(
                    {
                        "dtype": dtype_name,
                        "solver": solver_name,
                        "case_idx": i,
                        "mode": batch64["modes"][i],
                        "cond_scale": cond_scales[i % len(cond_scales)],
                        "cond_A": float(cond_A_np[i]),
                        "valid": bool(valid_np[i]),
                        "v1_max_err": float(v_err[i]),
                        "v1_rel_err": float(v_rel[i]),
                        "f_max_err_N": float(f_err[i]),
                        "true_norm_res": float(true_res[i]),
                    }
                )

    csv_path = out_dir / "part_e_cpu_accuracy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    res = sanitize_json_value(
        {
            "n_cases": n_cases,
            "cond_scales": cond_scales,
            "cond_A_range": [float(np.min(cond_A_np)), float(np.max(cond_A_np))],
            "summary_by_config": summary_by_cfg,
            "csv_path": str(csv_path),
        }
    )
    (out_dir / "part_e_cpu_accuracy.json").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# Part F: CPU & Local CUDA Batched Throughput Benchmark
# ---------------------------------------------------------------------------
def _time_fn_cpu(fn, warmup: int = 5, repeats: int = 25) -> Tuple[float, float]:
    for _ in range(warmup):
        fn()
    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times_ms)), float(np.percentile(times_ms, 95))


def _time_fn_cuda(fn, warmup: int = 10, repeats: int = 40) -> Tuple[float, float, float]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(repeats):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times_ms.append(float(ev0.elapsed_time(ev1)))
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    return float(np.median(times_ms)), float(np.percentile(times_ms, 95)), peak_mb


def run_part_f_benchmarks(
    out_dir: Path,
    device_req: str = "auto",
    batch_sizes: Sequence[int] = (1, 4, 32, 128, 256, 512, 1024, 2048),
) -> Dict[str, Any]:
    """Benchmark CPU and (if available) local CUDA batched solvers, separating kernel/assembly/H2D+D2H."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cuda_avail = torch.cuda.is_available()
    dev = "cuda" if (device_req == "auto" and cuda_avail) else (device_req if device_req != "auto" else "cpu")
    if dev == "cuda" and not cuda_avail:
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    env_info = {
        "device": dev,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": cuda_avail,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_avail else None,
        "gpu_total_vram_mb": (
            float(torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0)) if cuda_avail else None
        ),
        "python_version": platform.python_version(),
        "torch_num_threads": torch.get_num_threads(),
    }

    # Load cached real G1 base template if present (allows CUDA venv without mujoco), else build live
    tpl_path = out_dir / "part_ef_base16_template.pt"
    if tpl_path.exists():
        base_16 = torch.load(tpl_path, map_location="cpu", weights_only=False)
    else:
        base_16 = build_realistic_g1_batch_tensors(16, seed=20261226, dtype=torch.float64, device="cpu")
    h = float(base_16["h"])

    # Save full 192-case CPU float64 reference so isolated CUDA venv can verify CUDA fp32/fp64 accuracy & isolation!
    torch.save(
        {
            "A0": batch64["A0"].cpu(),
            "J_z": batch64["J_z"].cpu(),
            "E_2": batch64["E_2"].cpu(),
            "J_6": batch64["J_6"].cpu(),
            "c": batch64["c"].cpu(),
            "v_free": batch64["v_free"].cpu(),
            "h": h,
            "modes": batch64["modes"],
            "cond_scales": cond_scales,
            "cond_A_np": cond_A_np,
            "v1_ref_np": v1_ref_np,
            "fv_ref_np": fv_ref_np,
        },
        out_dir / "part_e_ref192.pt",
    )

    rows: List[Dict[str, Any]] = []
    dtypes_to_run = [("float64", torch.float64), ("float32", torch.float32)]

    for dtype_name, dt in dtypes_to_run:
        for B in batch_sizes:
            rep = (B + 15) // 16
            A0_cpu = base_16["A0"].repeat(rep, 1, 1)[:B].to(dt).contiguous()
            Jz_cpu = base_16["J_z"].repeat(rep, 1, 1)[:B].to(dt).contiguous()
            E2_cpu = base_16["E_2"].repeat(rep, 1, 1, 1)[:B].to(dt).contiguous()
            J6_cpu = base_16["J_6"].repeat(rep, 1, 1)[:B].to(dt).contiguous()
            c_cpu = base_16["c"].repeat(rep, 1)[:B].to(dt).contiguous()
            vf_cpu = base_16["v_free"].repeat(rep, 1)[:B].to(dt).contiguous()

            try:
                A0_d = A0_cpu.to(dev)
                Jz_d = Jz_cpu.to(dev)
                E2_d = E2_cpu.to(dev)
                J6_d = J6_cpu.to(dev)
                c_d = c_cpu.to(dev)
                vf_d = vf_cpu.to(dev)

                # Pre-assembled A and rhs for fixed-input kernel-only timing
                D_d = torch.bmm(Jz_d.transpose(-1, -2) * (h * c_d).unsqueeze(1), Jz_d)
                A_fixed = 0.5 * ((A0_d + D_d) + (A0_d + D_d).transpose(-1, -2))
                rhs_fixed = torch.bmm(A0_d, vf_d.unsqueeze(-1))

                bench_specs = [
                    ("direct43_kernel_only", lambda: torch.cholesky_solve(rhs_fixed, torch.linalg.cholesky_ex(A_fixed, check_errors=False)[0])),
                    ("direct43_assemble_solve", lambda: batched_solve_direct_43(A0_d, Jz_d, c_d, h, vf_d, compute_residual=False)),
                    ("woodbury16_assemble_solve", lambda: batched_solve_woodbury_16(A0_d, Jz_d, c_d, h, vf_d, compute_residual=False)),
                    ("foot6d_assemble_solve", lambda: batched_solve_foot6d_rigid(A0_d, E2_d, J6_d, c_d, h, vf_d, compute_residual=False)),
                ]
                if dev == "cuda":
                    def _h2d_foot6d_d2h():
                        o = batched_solve_foot6d_rigid(
                            A0_cpu.to(dev), E2_cpu.to(dev), J6_cpu.to(dev), c_cpu.to(dev), h, vf_cpu.to(dev), compute_residual=False
                        )
                        return o.patch_force_visc.to("cpu")

                    bench_specs.append(("foot6d_h2d_solve_d2h", _h2d_foot6d_d2h))

                for bname, bfn in bench_specs:
                    if dev == "cuda":
                        med_ms, p95_ms, peak_mb = _time_fn_cuda(bfn)
                    else:
                        med_ms, p95_ms = _time_fn_cpu(bfn, warmup=3, repeats=15 if B <= 256 else 7)
                        peak_mb = 0.0
                    env_steps_per_s = float(B / max(med_ms * 1e-3, 1e-12))
                    rows.append(
                        {
                            "device": dev,
                            "dtype": dtype_name,
                            "batch_size": B,
                            "benchmark": bname,
                            "median_ms": med_ms,
                            "p95_ms": p95_ms,
                            "per_env_us": (med_ms * 1e3) / B,
                            "env_steps_per_s": env_steps_per_s,
                            "peak_vram_mb": peak_mb,
                            "status": "OK",
                        }
                    )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    if dev == "cuda":
                        torch.cuda.empty_cache()
                    rows.append(
                        {
                            "device": dev,
                            "dtype": dtype_name,
                            "batch_size": B,
                            "benchmark": "OOM",
                            "median_ms": float("nan"),
                            "p95_ms": float("nan"),
                            "per_env_us": float("nan"),
                            "env_steps_per_s": 0.0,
                            "peak_vram_mb": float("nan"),
                            "status": f"OOM: {exc}",
                        }
                    )
                else:
                    raise

    tag = "cuda" if dev == "cuda" else "cpu"
    csv_path = out_dir / f"part_f_bench_{tag}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    res = sanitize_json_value(
        {
            "env_info": env_info,
            "device": dev,
            "rows": rows,
            "csv_path": str(csv_path),
        }
    )
    (out_dir / f"part_f_bench_{tag}.json").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    return res


def run_part_f_cuda_accuracy_and_isolation(out_dir: Path, ref_pt_path: Optional[Path] = None) -> Dict[str, Any]:
    """Verify CUDA fp32 (and fp64) accuracy vs CPU fp64 reference and test GPU anomaly isolation."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available for run_part_f_cuda_accuracy_and_isolation")
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = ref_pt_path if ref_pt_path is not None else (out_dir / "part_e_ref192.pt")
    ref = torch.load(ref_path, map_location="cpu", weights_only=False)

    A0_64 = ref["A0"]
    Jz_64 = ref["J_z"]
    E2_64 = ref["E_2"]
    J6_64 = ref["J_6"]
    c_64 = ref["c"]
    vf_64 = ref["v_free"]
    h = float(ref["h"])
    cond_scales = ref["cond_scales"]
    cond_A_np = np.asarray(ref["cond_A_np"], dtype=np.float64)
    v1_ref_np = np.asarray(ref["v1_ref_np"], dtype=np.float64)
    fv_ref_np = np.asarray(ref["fv_ref_np"], dtype=np.float64)
    n_cases = int(A0_64.shape[0])
    w25_mask = np.array([(i % len(cond_scales)) == 0 for i in range(n_cases)], dtype=bool)

    acc_summary: Dict[str, Any] = {}
    isolation_summary: Dict[str, Any] = {}

    for dtype_name, dt in (("float32", torch.float32), ("float64", torch.float64)):
        A0_g = A0_64.to(device="cuda", dtype=dt)
        Jz_g = Jz_64.to(device="cuda", dtype=dt)
        E2_g = E2_64.to(device="cuda", dtype=dt)
        J6_g = J6_64.to(device="cuda", dtype=dt)
        c_g = c_64.to(device="cuda", dtype=dt)
        vf_g = vf_64.to(device="cuda", dtype=dt)

        solvers = (
            ("direct43", lambda a, j, e, j6, cc, v: batched_solve_direct_43(a, j, cc, h, v, compute_residual=True)),
            ("woodbury16", lambda a, j, e, j6, cc, v: batched_solve_woodbury_16(a, j, cc, h, v, compute_residual=True)),
            ("foot6d", lambda a, j, e, j6, cc, v: batched_solve_foot6d_rigid(a, e, j6, cc, h, v, J_z_opt=j, compute_residual=True)),
        )
        for sname, sfn in solvers:
            out = sfn(A0_g, Jz_g, E2_g, J6_g, c_g, vf_g)
            torch.cuda.synchronize()
            v1_got = out.v1.detach().cpu().to(torch.float64).numpy()
            fv_got = out.patch_force_visc.detach().cpu().to(torch.float64).numpy()
            valid_np = out.valid_mask.detach().cpu().numpy()
            true_res = _compute_batch_residual(A0_64, Jz_64, c_64, h, vf_64, out.v1.detach().cpu().to(torch.float64)).numpy()
            v_err = np.max(np.abs(v1_got - v1_ref_np), axis=-1)
            f_err = np.max(np.abs(fv_got - fv_ref_np), axis=-1)

            key = f"cuda_{dtype_name}_{sname}"
            acc_summary[key] = {
                "n_valid": int(np.sum(valid_np)),
                "n_total": n_cases,
                "all_finite": bool(np.all(np.isfinite(v1_got)) and np.all(np.isfinite(fv_got))),
                "w25_v1_err_p95": float(np.percentile(v_err[w25_mask], 95)),
                "w25_v1_err_max": float(np.max(v_err[w25_mask])),
                "w25_f_err_max_N": float(np.max(f_err[w25_mask])),
                "w25_true_res_max": float(np.max(true_res[w25_mask])),
                "all_cond_v1_err_max": float(np.max(v_err)),
                "all_cond_f_err_max_N": float(np.max(f_err)),
                "all_cond_true_res_max": float(np.max(true_res)),
            }

            # GPU anomaly isolation test: poison env 3 (non-SPD -I), env 7 (NaN v_free), env 11 (Inf c)
            A0_bad = A0_g.clone()
            A0_bad[3] = -torch.eye(43, device="cuda", dtype=dt)
            vf_bad = vf_g.clone()
            vf_bad[7, 0] = float("nan")
            c_bad = c_g.clone()
            c_bad[11, 0] = float("inf")
            out_bad = sfn(A0_bad, Jz_g, E2_g, J6_g, c_bad, vf_bad)
            torch.cuda.synchronize()
            vb = out_bad.valid_mask.detach().cpu().numpy()
            v1_b = out_bad.v1.detach().cpu().to(torch.float64).numpy()
            healthy_idx = [i for i in range(n_cases) if i not in (3, 7, 11)]
            healthy_diff = float(np.max(np.abs(v1_b[healthy_idx] - v1_got[healthy_idx])))
            bad_flagged = bool((not vb[3]) and (not vb[7]) and (not vb[11]))
            healthy_all_ok = bool(np.all(vb[healthy_idx]))
            isolation_summary[key] = {
                "bad_envs_flagged": bad_flagged,
                "healthy_all_valid": healthy_all_ok,
                "healthy_max_diff_vs_clean": healthy_diff,
                "isolation_passed": bool(bad_flagged and healthy_all_ok and healthy_diff < (1e-5 if dtype_name == "float32" else 1e-12)),
            }

    res = sanitize_json_value(
        {
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "n_cases": n_cases,
            "cond_A_range": [float(np.min(cond_A_np)), float(np.max(cond_A_np))],
            "cuda_accuracy_vs_cpu_fp64": acc_summary,
            "cuda_anomaly_isolation": isolation_summary,
        }
    )
    (out_dir / "part_f_cuda_accuracy_isolation.json").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    return res
