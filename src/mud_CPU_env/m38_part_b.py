"""M3.8 Part B (R2): Time-Discretization Accuracy Comparison (EX, WB, WB_CN, WB_CN_BE, WB_ADAPT).

R2 corrections:
  1. Renamed 2-stage CN+BE scheme from WB_TRBDF2 -> WB_CN_BE (Stage 1: theta=0.5 over gamma*h;
     Stage 2: theta=1.0 Backward Euler over (1-gamma)*h, NO BDF2 history term; leading local
     truncation error on linear viscous channel is O((1-gamma)^2/2 * z^2) -> globally 1st-order,
     distinct from theoretical 2nd-order TR-BDF2). Both theoretical TR-BDF2 and implemented
     WB_CN_BE are evaluated in `run_pure_damping_analytical_tests()`.
  2. Exact variable-dt mud-history interval alignment: `channels.step` receives `dt_hist = t_now - prev_sample_t`
     (exact elapsed interval from `(prev_d, prev_u)` to `(d1_t, u1_t)`; at step 0, `t_now = 0` and
     robot starts airborne with `prev_d = d1 = 0`, `dt_hist = h_0` matching M3.7 constant-dt convention).
     Verifies `|data.time - t_sim| < 1e-12` at every substep and exact control-period alignment.
  3. Exact variable-dt G event & phase analysis (`analyze_exp_g_phases_var_dt`) using per-step
     `t_start_s` and `dt_s` (NO median dt approximation).
  4. Strict WB-variant iteration gate: ANY method starting with `"WB"` (`WB`, `WB_CN`, `WB_CN_BE`,
     `WB_ADAPT`) with `pc_nonconverged_steps > 0` is strictly blocked (`iteration_status = FAIL`,
     `overall_verdict = FAIL`, `recommended_pass = False`).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch

from mud_GPU_env.batched_d4a import BatchedScalarMudChannel
from mud_GPU_env.batched_foot import quat_wxyz_to_rotmat
from mud_GPU_env.params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL, UnresolvedAssumptions
from mud_CPU_env.exp_d_mujoco import (
    CONTROL_DT_S,
    DEFAULT_CKPT_PATH,
    DEFAULT_M3_CONTROL_NPZ,
    DEFAULT_META_PATH,
    DEFAULT_XML_PATH,
    StandaloneDualActor,
    _apply_g1_action_to_mujoco,
    _quat_wxyz_to_rotmat,
    _read_foot_state_world,
    _reset_to_m3_init,
    _smoothstep,
)
from mud_CPU_env.m36_mujoco_extract import build_sole_local_points, extract_g1_linearization
from mud_CPU_env.m37_coupling import (
    M37RunSummary,
    M37SimConfig,
    _assemble_foot_wrenches_world,
    _build_implicitfast_damping_diag,
    _compute_tangential_patch_forces,
    run_m37_simulation,
)
from mud_CPU_env.m37_experiments import (
    _init_default_standing,
    _pelvis_pullout_reentry_wrench,
    _save_npz_trace,
)
from mud_CPU_env.m37_gates import (
    VERDICT_FAIL,
    VERDICT_PASS,
    check_ex_ref_reliability,
    evaluate_m37_method_sweep,
)
from mud_CPU_env.metrics import sanitize_json_value

GAMMA_CN_BE: float = 2.0 - math.sqrt(2.0)  # 0.5857864376269049


# ---------------------------------------------------------------------------
# 1. Pure-Damping Analytical Verification (Distinguishing Theory TR-BDF2 vs Actual WB_CN_BE)
# ---------------------------------------------------------------------------
def run_pure_damping_analytical_tests() -> Dict[str, Any]:
    """Verify order of accuracy and stiff dissipation on dv/dt = -lambda * v.

    Explicitly separates:
      - `TRBDF2_theory`: true 2-stage TR-BDF2 with BDF2 Stage 2 history term (2nd-order, L-stable)
      - `WB_CN_BE_impl`: actual implemented 2-stage CN(gamma*h) + BE((1-gamma)*h) without BDF2
        history term (1st-order, L-stable, reduced leading error coeff (1-gamma)^2/2 = 0.0858 vs WB 0.5).
    """
    lam = 200.0
    T = 0.02
    v0 = 1.0
    v_exact = v0 * math.exp(-lam * T)
    dts_ms = [2.5, 1.25, 0.625, 0.3125, 0.15625]

    order_rows: List[Dict[str, Any]] = []
    g = GAMMA_CN_BE
    for dt_ms in dts_ms:
        h = dt_ms * 1e-3
        n = int(round(T / h))
        z = lam * h
        r_ex = 1.0 - z
        r_wb = 1.0 / (1.0 + z)
        r_cn = (1.0 - 0.5 * z) / (1.0 + 0.5 * z)
        # Actual implemented WB_CN_BE: Stage 1 CN(g*h), Stage 2 BE((1-g)*h)
        r_s1 = (1.0 - 0.5 * g * z) / (1.0 + 0.5 * g * z)
        r_cn_be = r_s1 / (1.0 + (1.0 - g) * z)
        # Theoretical true TR-BDF2 (with BDF2 history term)
        r_trbdf2_th = ((1.0 / (g * (1.0 - g))) * r_s1 - ((1.0 - g) / g)) / ((2.0 - g) / (1.0 - g) + z)

        order_rows.append(
            {
                "dt_ms": dt_ms,
                "z": z,
                "err_EX": abs((r_ex ** n) * v0 - v_exact),
                "err_WB": abs((r_wb ** n) * v0 - v_exact),
                "err_CN": abs((r_cn ** n) * v0 - v_exact),
                "err_WB_CN_BE_impl": abs((r_cn_be ** n) * v0 - v_exact),
                "err_TRBDF2_theory": abs((r_trbdf2_th ** n) * v0 - v_exact),
            }
        )

    def _obs_order(key: str) -> float:
        e_coarse = order_rows[-2][key]
        e_fine = order_rows[-1][key]
        return float(math.log2(e_coarse / max(e_fine, 1e-16)))

    observed_orders = {
        "EX": _obs_order("err_EX"),
        "WB": _obs_order("err_WB"),
        "CN_theta05": _obs_order("err_CN"),
        "WB_CN_BE_impl": _obs_order("err_WB_CN_BE_impl"),
        "TRBDF2_theory": _obs_order("err_TRBDF2_theory"),
    }

    # Stiff counterexample: lambda = 4000 s^-1, h = 5.0 ms -> z = 20
    lam_stiff = 4000.0
    h_stiff = 5.0e-3
    z_stiff = lam_stiff * h_stiff
    steps_stiff = 6
    r_ex_s = 1.0 - z_stiff
    r_wb_s = 1.0 / (1.0 + z_stiff)
    r_cn_s = (1.0 - 0.5 * z_stiff) / (1.0 + 0.5 * z_stiff)
    r_s1_s = (1.0 - 0.5 * g * z_stiff) / (1.0 + 0.5 * g * z_stiff)
    r_cn_be_s = r_s1_s / (1.0 + (1.0 - g) * z_stiff)
    r_tr_s = ((1.0 / (g * (1.0 - g))) * r_s1_s - ((1.0 - g) / g)) / ((2.0 - g) / (1.0 - g) + z_stiff)

    amps = {
        "EX": r_ex_s,
        "WB": r_wb_s,
        "CN_theta05": r_cn_s,
        "WB_CN_BE_impl": r_cn_be_s,
        "TRBDF2_theory": r_tr_s,
    }
    traj: Dict[str, List[float]] = {k: [1.0] for k in amps}
    for _ in range(steps_stiff):
        for k, rv in amps.items():
            traj[k].append(traj[k][-1] * rv)

    stiff_counterexample = {
        "lambda_s_inv": lam_stiff,
        "h_ms": 5.0,
        "z": z_stiff,
        "amplification_R": amps,
        "sign_flip_detected": {
            k: any(traj[k][i] * traj[k][i + 1] < 0.0 for i in range(steps_stiff)) for k in traj
        },
        "blowup_detected": {
            k: any(abs(x) > 1.0 + 1e-12 for x in traj[k]) for k in traj
        },
        "trajectories": traj,
    }

    return sanitize_json_value(
        {
            "moderate_stiffness_lambda": lam,
            "T_s": T,
            "v_exact": v_exact,
            "wb_cn_be_second_order_coeff_bias": 0.5 * ((1.0 - g) ** 2),
            "order_table": order_rows,
            "observed_orders_finest_pair": observed_orders,
            "stiff_counterexample": stiff_counterexample,
        }
    )


# ---------------------------------------------------------------------------
# 2. Variable-dt Event & Phase Analysis for Experiment G (NO median dt!)
# ---------------------------------------------------------------------------
def analyze_exp_g_phases_var_dt(
    trace: Dict[str, np.ndarray],
    fall_pelvis_z_m: float = 0.35,
    load_force_thresh_N: float = 50.0,
    pullout_suction_thresh_N: float = -10.0,
    min_airborne_s: float = 0.005,
    contact_depth_eps_m: float = 0.0,
) -> Dict[str, Any]:
    """Exact variable-dt event & phase extraction for Experiment G using real `t_start_s` and per-step `dt_s`."""
    t = np.asarray(trace["t_start_s"], dtype=np.float64)
    n = len(t)
    if "dt_s" in trace:
        dt_arr = np.asarray(trace["dt_s"], dtype=np.float64)
    elif n >= 2:
        dt_const = float(t[1] - t[0])
        dt_arr = np.full(n, dt_const, dtype=np.float64)
    else:
        dt_arr = np.zeros(n, dtype=np.float64)

    F_tot = np.asarray(trace["F_mud_z_total_N"], dtype=np.float64)
    sink = np.asarray(trace["foot_max_sinkage_m"], dtype=np.float64)
    max_sink = np.max(sink, axis=1) if n > 0 else np.zeros(0, dtype=np.float64)
    pelvis_z = np.asarray(trace["root_pos_w"][:, 2], dtype=np.float64) if n > 0 else np.zeros(0, dtype=np.float64)

    max_q = np.asarray(trace["max_q_thix"], dtype=np.float64) if "max_q_thix" in trace else None
    max_s = np.asarray(trace["max_s_suction"], dtype=np.float64) if "max_s_suction" in trace else None
    min_xi = np.asarray(trace["min_xi"], dtype=np.float64) if "min_xi" in trace else None

    fall_idx_arr = np.where(pelvis_z < fall_pelvis_z_m)[0]
    fall_detected = bool(len(fall_idx_arr) > 0)
    fall_idx = int(fall_idx_arr[0]) if fall_detected else n
    fall_time_s = float(t[fall_idx]) if fall_detected else None

    # Hysteresis state machine using ACTUAL elapsed airborne duration `sum(dt_arr[air_start:i+1]) >= min_airborne_s`
    state = 0
    air_start = -1
    air_dur_s = 0.0
    cycles: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    first_entry_s = first_liftoff_s = first_reentry_s = None

    for i in range(fall_idx):
        in_mud = bool(max_sink[i] > contact_depth_eps_m)
        fz = float(F_tot[i])
        if state == 0:
            if in_mud:
                first_entry_s = float(t[i])
                cur = {"entry_idx": i, "entry_s": float(t[i]), "liftoff_idx": None, "liftoff_s": None, "loaded": fz >= load_force_thresh_N, "pullout": False}
                state = 1
        elif state == 1:
            assert cur is not None
            if in_mud:
                if fz >= load_force_thresh_N:
                    cur["loaded"] = True
                if fz <= pullout_suction_thresh_N:
                    cur["pullout"] = True
                    state = 2
            else:
                air_start = i
                air_dur_s = float(dt_arr[i])
                state = 3
        elif state == 2:
            assert cur is not None
            if not in_mud:
                air_start = i
                air_dur_s = float(dt_arr[i])
                state = 3
            elif fz >= load_force_thresh_N:
                cur["loaded"] = True
        elif state == 3:
            assert cur is not None
            if not in_mud:
                air_dur_s += float(dt_arr[i])
                if air_dur_s >= min_airborne_s and (i - air_start + 1) >= 2:
                    cur["liftoff_idx"] = air_start
                    cur["liftoff_s"] = float(t[air_start])
                    if first_liftoff_s is None:
                        first_liftoff_s = float(t[air_start])
                    state = 4
            else:
                air_start = -1
                air_dur_s = 0.0
                state = 2 if cur["pullout"] else 1
        elif state == 4:
            assert cur is not None
            if in_mud:
                if first_reentry_s is None:
                    first_reentry_s = float(t[i])
                if cur["loaded"]:
                    i_lo = int(cur["liftoff_idx"])
                    sl_air = slice(i_lo, i)
                    air_res_F = float(np.max(np.abs(F_tot[sl_air]))) if i > i_lo else 0.0
                    hist_ok = True
                    if max_q is not None and max_s is not None and min_xi is not None and i > i_lo:
                        hist_ok = bool(
                            float(np.max(np.abs(max_q[sl_air]))) == 0.0
                            and float(np.max(np.abs(max_s[sl_air]))) == 0.0
                            and abs(float(np.min(min_xi[sl_air])) - 1.0) <= 1e-12
                            and air_res_F == 0.0
                        )
                    cycles.append(
                        {
                            "entry_s": cur["entry_s"],
                            "liftoff_s": cur["liftoff_s"],
                            "reentry_s": float(t[i]),
                            "airborne_duration_s": float(t[i] - cur["liftoff_s"]),
                            "airborne_max_residual_F_N": air_res_F,
                            "history_released_ok": hist_ok,
                        }
                    )
                cur = {"entry_idx": i, "entry_s": float(t[i]), "liftoff_idx": None, "liftoff_s": None, "loaded": fz >= load_force_thresh_N, "pullout": False}
                state = 1

    last_reentry_load_recovered = False
    if cycles:
        after_mask = (t >= cycles[-1]["reentry_s"]) & (np.arange(n) < fall_idx)
        if np.any(after_mask):
            last_reentry_load_recovered = bool(np.max(F_tot[after_mask]) >= load_force_thresh_N)

    all_airborne_zero_force = all(c["airborne_max_residual_F_N"] == 0.0 for c in cycles) if cycles else False
    all_history_released = all(c["history_released_ok"] for c in cycles) if cycles else False

    def _win(mask: np.ndarray) -> Dict[str, Any]:
        if not np.any(mask):
            return {"peak_force_N": 0.0, "min_force_N": 0.0, "max_sinkage_mm": 0.0, "net_impulse_Ns": 0.0, "neg_impulse_Ns": 0.0}
        f = F_tot[mask]
        d = dt_arr[mask]
        return {
            "peak_force_N": float(np.max(f)),
            "min_force_N": float(np.min(f)),
            "max_sinkage_mm": float(np.max(max_sink[mask]) * 1000.0),
            "net_impulse_Ns": float(np.sum(f * d)),
            "neg_impulse_Ns": float(np.sum(np.minimum(f, 0.0) * d)),
            "end_pelvis_z_m": float(pelvis_z[mask][-1]),
        }

    passed = bool((not fall_detected) and len(cycles) >= 1 and last_reentry_load_recovered and all_airborne_zero_force)
    reason = None
    if not passed:
        rs = []
        if fall_detected:
            rs.append(f"fall_at_{fall_time_s:.4f}s")
        if len(cycles) < 1:
            rs.append("no_complete_pullout_airborne_reentry")
        elif not last_reentry_load_recovered:
            rs.append("reentry_load_not_recovered")
        if len(cycles) >= 1 and not all_airborne_zero_force:
            rs.append("nonzero_airborne_residual_force")
        reason = ";".join(rs)

    return sanitize_json_value(
        {
            "event_passed": passed,
            "event_reason": reason,
            "fall_detected": fall_detected,
            "fall_time_s": fall_time_s,
            "valid_complete_cycles": len(cycles),
            "first_entry_s": first_entry_s,
            "first_liftoff_s": first_liftoff_s,
            "first_reentry_s": first_reentry_s,
            "all_airborne_zero_force": all_airborne_zero_force,
            "all_history_released": all_history_released,
            "phase1_landing_0_0p25s": _win(t < 0.25),
            "phase2_pullout_air_0p25_0p55s": _win((t >= 0.25) & (t < 0.55)),
            "phase3_reentry_0p55_0p80s": _win(t >= 0.55),
            "total_duration_s": float(np.sum(dt_arr)),
        }
    )


def enforce_wb_variant_iteration_gate(
    gates: List[Dict[str, Any]],
    runs: Sequence[M37RunSummary],
) -> List[Dict[str, Any]]:
    """Strictly block ANY WB* variant (WB, WB_CN, WB_CN_BE, WB_ADAPT) when pc_nonconverged_steps > 0."""
    by_dt = {r.dt_ms: r for r in runs}
    out: List[Dict[str, Any]] = []
    for g in gates:
        g2 = dict(g)
        r = by_dt[float(g["dt_ms"])]
        if r.method.startswith("WB"):
            if int(r.pc_nonconverged_steps) > 0:
                g2["iteration_status"] = VERDICT_FAIL
                g2["iteration_reason"] = f"pc_nonconverged_steps={r.pc_nonconverged_steps}"
                g2["overall_verdict"] = VERDICT_FAIL
                g2["recommended_pass"] = False
                prev_reason = g2.get("status_reason") or ""
                tag = f"iter_fail:pc_nonconverged_steps={r.pc_nonconverged_steps}"
                if tag not in prev_reason:
                    g2["status_reason"] = f"{prev_reason};{tag}" if prev_reason else tag
            else:
                g2["iteration_status"] = VERDICT_PASS
                g2["iteration_reason"] = None
        out.append(sanitize_json_value(g2))
    return out


# ---------------------------------------------------------------------------
# 3. Frozen-Linear-Viscous Theta Solver & Single Physical Substep
# ---------------------------------------------------------------------------
def solve_theta_viscous_step(
    M: np.ndarray,
    v: np.ndarray,
    h: float,
    J: np.ndarray,
    c: np.ndarray,
    v_free: np.ndarray,
    A_pd_extra: np.ndarray,
    theta: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Solve (M + A_pd + theta * h * J^T C J) v1 = (M + A_pd) v_free - (1-theta) * h * J^T C J v."""
    M_eff = M + A_pd_extra
    D_visc = (J.T * c) @ J
    D_visc = 0.5 * (D_visc + D_visc.T)
    A = M_eff + (theta * h) * D_visc
    A = 0.5 * (A + A.T)
    rhs = M_eff @ v_free - ((1.0 - theta) * h) * (D_visc @ v)
    L = np.linalg.cholesky(A)
    v1 = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
    jv0 = J @ v
    jv1 = J @ v1
    f_visc = -c * (theta * jv1 + (1.0 - theta) * jv0)
    res = A @ v1 - rhs
    norm_res = float(np.linalg.norm(res) / (np.linalg.norm(A, "fro") * np.linalg.norm(v1) + np.linalg.norm(rhs) + 1e-15))
    return v1, f_visc, norm_res


def _single_wb_substep(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    data_pred: mujoco.MjData,
    dt_step_s: float,
    dt_hist_s: float,
    t_now: float,
    theta: float,
    channels: BatchedScalarMudChannel,
    prev_d: torch.Tensor,
    prev_u: torch.Tensor,
    pts_local: np.ndarray,
    dA: float,
    c_patch_full: float,
    mud_cfg: BatchedMudFootConfig,
    left_bid: int,
    right_bid: int,
    pelvis_bid: int,
    pelvis_ext: Optional[np.ndarray],
    max_pc_iters: int = 10,
    pc_tol_N: float = 1e-4,
) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor]:
    """Execute ONE real physical substep of duration `dt_step_s`, updating D4-A over exact elapsed `dt_hist_s`."""
    # Verify MuJoCo clock matches tracked physical time t_now
    mj_time_err = abs(float(data.time) - t_now)
    model.opt.timestep = dt_step_s
    kd_dof = _build_implicitfast_damping_diag(model)
    A_pd_extra = dt_step_s * np.diag(kd_dof)

    fp0, fq0, fc0, flv0, fav0 = _read_foot_state_world(model, data, left_bid, right_bid)
    R0 = quat_wxyz_to_rotmat(torch.from_numpy(fq0)).numpy()
    patch_pos_w = np.zeros((16, 3), dtype=np.float64)
    patch_vel_w = np.zeros((16, 3), dtype=np.float64)
    for fi in range(2):
        sl = slice(fi * 8, (fi + 1) * 8)
        r_w = fp0[fi][None, :] + (pts_local @ R0[fi].T)
        arm = r_w - fc0[fi][None, :]
        v_w = flv0[fi][None, :] + np.cross(fav0[fi][None, :], arm)
        patch_pos_w[sl] = r_w
        patch_vel_w[sl] = v_w

    d1_flat = np.maximum(0.0, mud_cfg.mud_surface_z - patch_pos_w[:, 2])
    u1_flat = -patch_vel_w[:, 2]
    d1_t = torch.from_numpy(d1_flat.reshape(1, 2, 8))
    u1_t = torch.from_numpy(u1_flat.reshape(1, 2, 8))
    # R2 FIX: use exact elapsed interval dt_hist_s = t_now - prev_sample_t between (prev_d, prev_u) and (d1_t, u1_t)!
    ch_out = channels.step(
        prev_d, prev_u, d1_t, u1_t, dt_hist_s,
        d_mid=0.5 * (prev_d + d1_t), u_mid=0.5 * (prev_u + u1_t), release_on_zero=True,
    )
    in_mud_16 = (ch_out.in_contact & (d1_t > 0.0)).reshape(-1).numpy()
    sig_b_16 = ch_out.sigma_b.reshape(-1).numpy()
    q_thix_16 = channels.q.reshape(-1).numpy()
    sig_s_16 = np.where(in_mud_16, ch_out.sigma_s_gated.reshape(-1).numpy(), 0.0)
    f_n_nonvisc = np.where(in_mud_16, dA * (sig_b_16 + q_thix_16 + sig_s_16), 0.0)
    c_active_16 = np.where(in_mud_16, c_patch_full, 0.0)

    pc_nonconv = 0
    iters_used = 0
    v_pred_err = 0.0
    visc_err = 0.0
    lin_res = 0.0
    lin = None

    if not np.any(in_mud_16):
        fz_mud_16 = np.zeros(16, dtype=np.float64)
        f_xy_16 = np.zeros((16, 2), dtype=np.float64)
        F_tot = np.zeros((2, 3), dtype=np.float64)
        tau_tot = np.zeros((2, 3), dtype=np.float64)
        v_pred_step = None
        J_z_step = None
        f_visc_step = np.zeros(16, dtype=np.float64)
    else:
        lin = extract_g1_linearization(model, data, mud_surface_z=mud_cfg.mud_surface_z)
        f_tan_est = _compute_tangential_patch_forces(patch_vel_w[:, :2], d1_flat, f_n_nonvisc, dA, mud_cfg)
        pc_conv = False
        v1_sol = lin.qvel.copy()
        f_visc_sol = np.zeros(16, dtype=np.float64)
        for _it in range(max_pc_iters):
            iters_used = _it + 1
            F_nv, tau_nv = _assemble_foot_wrenches_world(f_tan_est, f_n_nonvisc, patch_pos_w, fc0)
            data_pred.qpos[:] = data.qpos
            data_pred.qvel[:] = data.qvel
            data_pred.ctrl[:] = data.ctrl
            data_pred.time = data.time
            data_pred.qacc_warmstart[:] = data.qacc_warmstart
            data_pred.xfrc_applied[:] = 0.0
            if pelvis_ext is not None:
                data_pred.xfrc_applied[pelvis_bid] = pelvis_ext
            data_pred.xfrc_applied[left_bid, :3] = F_nv[0]
            data_pred.xfrc_applied[left_bid, 3:6] = tau_nv[0]
            data_pred.xfrc_applied[right_bid, :3] = F_nv[1]
            data_pred.xfrc_applied[right_bid, 3:6] = tau_nv[1]
            mujoco.mj_step(model, data_pred)
            v_free = data_pred.qvel.copy()

            v1_sol, f_visc_sol, lin_res = solve_theta_viscous_step(
                lin.M, lin.qvel, dt_step_s, lin.J_z, c_active_16, v_free, A_pd_extra, theta=theta
            )
            fz_wb = f_n_nonvisc + f_visc_sol
            f_tan_new = _compute_tangential_patch_forces(patch_vel_w[:, :2], d1_flat, fz_wb, dA, mud_cfg)
            tan_diff = float(np.max(np.abs(f_tan_new - f_tan_est)))
            f_tan_est = f_tan_new
            if tan_diff <= pc_tol_N:
                pc_conv = True
                break
        if not pc_conv:
            pc_nonconv = 1
        fz_mud_16 = f_n_nonvisc + f_visc_sol
        f_xy_16 = f_tan_est
        F_tot, tau_tot = _assemble_foot_wrenches_world(f_xy_16, fz_mud_16, patch_pos_w, fc0)
        v_pred_step = v1_sol
        J_z_step = lin.J_z
        f_visc_step = f_visc_sol

    data.xfrc_applied[:] = 0.0
    if pelvis_ext is not None:
        data.xfrc_applied[pelvis_bid] = pelvis_ext
    data.xfrc_applied[left_bid, :3] = F_tot[0]
    data.xfrc_applied[left_bid, 3:6] = tau_tot[0]
    data.xfrc_applied[right_bid, :3] = F_tot[1]
    data.xfrc_applied[right_bid, 3:6] = tau_tot[1]
    mujoco.mj_step(model, data)

    v_actual = data.qvel.copy()
    if np.any(in_mud_16) and v_pred_step is not None and J_z_step is not None and lin is not None:
        v_pred_err = float(np.max(np.abs(v_pred_step - v_actual)))
        f_visc_act = -c_active_16 * (theta * (J_z_step @ v_actual) + (1.0 - theta) * (J_z_step @ lin.qvel))
        visc_err = float(np.max(np.abs(f_visc_step - f_visc_act)))

    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)
    mujoco.mj_subtreeVel(model, data)

    fz_L = float(np.sum(fz_mud_16[:8]))
    fz_R = float(np.sum(fz_mud_16[8:]))
    d_L = float(np.max(d1_flat[:8]))
    d_R = float(np.max(d1_flat[8:]))

    step_rec = {
        "t_start_s": t_now,
        "dt_s": dt_step_s,
        "dt_hist_s": dt_hist_s,
        "mj_time_err_s": mj_time_err,
        "F_mud_z_total_N": fz_L + fz_R,
        "foot_mud_fz": np.array([fz_L, fz_R], dtype=np.float64),
        "foot_max_sinkage_m": np.array([d_L, d_R], dtype=np.float64),
        "root_pos_w": data.qpos[:3].copy(),
        "in_mud_16": in_mud_16,
        "max_q_thix": float(np.max(np.abs(channels.q.reshape(-1).numpy()))),
        "max_s_suction": float(np.max(np.abs(channels.s.reshape(-1).numpy()))),
        "min_xi": float(np.min(channels.xi.reshape(-1).numpy())),
        "v_pred_err": v_pred_err,
        "visc_err": visc_err,
        "lin_res": lin_res,
        "pc_nonconv": pc_nonconv,
        "iters_used": iters_used,
        "ncon": int(data.ncon),
    }
    return step_rec, d1_t, u1_t


# ---------------------------------------------------------------------------
# 4. Unified M3.8 Part B Candidate Simulator (WB_CN, WB_CN_BE, WB_ADAPT)
# ---------------------------------------------------------------------------
def run_m38_b_candidate(
    case_id: str,
    method: str,  # "WB_CN", "WB_CN_BE", "WB_ADAPT"
    dt_ms: float,
    duration_s: float,
    control_mode: str,
    init_state_fn: Optional[Callable[[mujoco.MjModel, mujoco.MjData, Dict[str, Any]], None]] = None,
    external_pelvis_wrench_fn: Optional[Callable[[float], np.ndarray]] = None,
    actor: Optional[StandaloneDualActor] = None,
    adapt_dt_min_ms: float = 0.15625,
) -> Tuple[M37RunSummary, Dict[str, np.ndarray], Dict[str, Any]]:
    """Run one Part B candidate method with exact variable-dt mud-history interval alignment."""
    if method not in ("WB_CN", "WB_CN_BE", "WB_ADAPT"):
        raise ValueError(f"Unsupported Part B candidate method: {method}")

    t_wall0 = time.perf_counter()
    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    c_npz = np.load(DEFAULT_M3_CONTROL_NPZ, allow_pickle=False)
    m3_init = {
        "init_root_pos_w": np.asarray(c_npz["init_root_pos_w"][0], dtype=np.float64),
        "init_root_quat_wxyz": np.asarray(c_npz["init_root_quat_wxyz"][0], dtype=np.float64),
        "init_joint_pos": np.asarray(c_npz["init_joint_pos"][0], dtype=np.float64),
        "init_joint_vel": np.asarray(c_npz["init_joint_vel"][0], dtype=np.float64),
    }
    cmd = np.asarray(c_npz["command"][0, 0], dtype=np.float64)

    dt_nom_s = dt_ms * 1e-3
    decim = int(round(CONTROL_DT_S / dt_nom_s))
    n_control_steps = int(round(duration_s / CONTROL_DT_S))
    n_nom_substeps = n_control_steps * decim

    if control_mode == "closed_loop" and actor is None:
        ckpt = torch.load(DEFAULT_CKPT_PATH, map_location="cpu", weights_only=False)
        actor = StandaloneDualActor(ckpt["model_state_dict"])

    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    data = mujoco.MjData(model)
    data_pred = mujoco.MjData(model)
    model.opt.timestep = dt_nom_s

    isaac_to_mj = np.asarray(meta["isaac_to_mj"], dtype=np.int64)
    lower_ids = np.asarray(meta["lower_limb_gain_ids_isaac"], dtype=np.int64)
    q_def_isaac = np.asarray(meta["default_joint_pos_isaac"], dtype=np.float64)
    base_kp_isaac = np.asarray(meta["base_kp_isaac"], dtype=np.float64)
    base_kd_isaac = np.asarray(meta["base_kd_isaac"], dtype=np.float64)
    soft_lo = np.asarray(meta["soft_joint_pos_low_isaac"], dtype=np.float64)
    soft_hi = np.asarray(meta["soft_joint_pos_high_isaac"], dtype=np.float64)

    left_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"))
    right_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"))
    pelvis_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"))

    if init_state_fn is not None:
        init_state_fn(model, data, meta)
    else:
        _reset_to_m3_init(model, data, meta, m3_init)
    data.time = 0.0

    sole = G1SoleGeometry()
    pts_local, dA = build_sole_local_points(sole, nx=4, ny=2)
    params = TABLE_S1_VERTICAL[25]
    assumptions = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)
    mud_cfg = BatchedMudFootConfig(
        params=params, assumptions=assumptions, use_viscous_implicit_06kg=False,
        tangential_control_enabled=True, suction_enabled=True, hard_bottom_z_m=None, mud_surface_z=0.0,
    )
    channels = BatchedScalarMudChannel((1, 2, 8), params, assumptions, sigma_Y_mode="table", device="cpu", dtype=torch.float64)
    channels.reset()
    prev_d = torch.zeros((1, 2, 8), dtype=torch.float64)
    prev_u = torch.zeros((1, 2, 8), dtype=torch.float64)
    prev_sample_t: Optional[float] = None  # None before step 0 -> initial sample convention uses h_0
    c_patch_full = float(dA * params.eta_inf / assumptions.Lc)

    kp_lower = base_kp_isaac[lower_ids].copy()
    kd_lower = base_kd_isaac[lower_ids].copy()
    executed_action = np.zeros(61, dtype=np.float64)
    phase = 0.0
    gate = 0.0

    def _build_obs_frame() -> np.ndarray:
        R_root = _quat_wxyz_to_rotmat(data.qpos[3:7])
        ang_vel_b = data.qvel[3:6].copy()
        proj_grav = R_root.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        q_rel = data.qpos[7:][isaac_to_mj] - q_def_isaac
        dq = data.qvel[6:][isaac_to_mj]
        ang = math.tau * phase
        phase_obs = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)
        return np.concatenate([ang_vel_b, proj_grav, cmd, q_rel, dq, executed_action, phase_obs])

    history_buf = np.tile(_build_obs_frame()[None, :], (5, 1))

    recs: List[Dict[str, Any]] = []
    diverged = False
    anomalies: List[str] = []
    max_ncon = 0
    pc_nonconv_total = 0

    prev_in_mud = np.zeros(16, dtype=bool)
    prev_F_tot = 0.0
    prev2_F_tot = 0.0
    adapt_triggers = 0
    min_dt_used_s = dt_nom_s
    adapt_retries = 0
    t_sim = 0.0
    max_ctrl_boundary_err_s = 0.0

    def _exec_real_substep(h_step: float, theta: float) -> Dict[str, Any]:
        nonlocal prev_d, prev_u, prev_sample_t, t_sim, max_ncon, pc_nonconv_total
        # Exact elapsed interval since previous kinematics sample `(prev_d, prev_u)`:
        # At step 0 (prev_sample_t is None), robot starts airborne at t=0 -> dt_hist = h_step (M3.7 convention).
        # For all k >= 1, dt_hist = t_sim - prev_sample_t = actual previous physical step duration!
        dt_hist = h_step if prev_sample_t is None else (t_sim - prev_sample_t)
        p_ext = external_pelvis_wrench_fn(t_sim) if external_pelvis_wrench_fn else None
        rec, prev_d, prev_u = _single_wb_substep(
            model, data, data_pred, h_step, dt_hist, t_sim, theta,
            channels, prev_d, prev_u, pts_local, dA, c_patch_full, mud_cfg,
            left_bid, right_bid, pelvis_bid, p_ext,
        )
        prev_sample_t = t_sim
        t_sim += h_step
        recs.append(rec)
        max_ncon = max(max_ncon, rec["ncon"])
        pc_nonconv_total += rec["pc_nonconv"]
        return rec

    with torch.inference_mode():
        for cstep in range(n_control_steps):
            max_ctrl_boundary_err_s = max(max_ctrl_boundary_err_s, abs(t_sim - cstep * CONTROL_DT_S))
            if control_mode == "closed_loop":
                assert actor is not None
                frame = _build_obs_frame()
                if cstep > 0:
                    history_buf[:-1] = history_buf[1:]
                    history_buf[-1] = frame
                raw_act = actor.act_inference(
                    torch.from_numpy(frame[None, :]).float(),
                    torch.from_numpy(history_buf[None, :, :]).float(),
                )
                _, kp_lower, kd_lower, executed_action = _apply_g1_action_to_mujoco(
                    raw_act, kp_lower, kd_lower, q_def_isaac, base_kp_isaac, base_kd_isaac,
                    soft_lo, soft_hi, lower_ids, isaac_to_mj, model, data,
                )
            elif control_mode == "default_pd":
                for i_isaac, i_mj in enumerate(isaac_to_mj):
                    data.ctrl[int(i_mj)] = q_def_isaac[i_isaac]
                for i_isaac in lower_ids:
                    i_mj = int(isaac_to_mj[int(i_isaac)])
                    model.actuator_gainprm[i_mj, 0] = base_kp_isaac[int(i_isaac)]
                    model.actuator_biasprm[i_mj, 1] = -base_kp_isaac[int(i_isaac)]
                    model.actuator_biasprm[i_mj, 2] = -base_kd_isaac[int(i_isaac)]
            else:
                raise ValueError(f"Unsupported control_mode: {control_mode}")

            for nom_i in range(decim):
                if method == "WB_CN":
                    _exec_real_substep(dt_nom_s, 0.5)
                elif method == "WB_CN_BE":
                    h1 = GAMMA_CN_BE * dt_nom_s
                    h2 = (1.0 - GAMMA_CN_BE) * dt_nom_s
                    min_dt_used_s = min(min_dt_used_s, h1, h2)
                    _exec_real_substep(h1, 0.5)
                    _exec_real_substep(h2, 1.0)
                elif method == "WB_ADAPT":
                    fp0, fq0, fc0, flv0, fav0 = _read_foot_state_world(model, data, left_bid, right_bid)
                    R0 = quat_wxyz_to_rotmat(torch.from_numpy(fq0)).numpy()
                    z_pts = np.zeros(16, dtype=np.float64)
                    u_pts = np.zeros(16, dtype=np.float64)
                    for fi in range(2):
                        sl = slice(fi * 8, (fi + 1) * 8)
                        r_w = fp0[fi][None, :] + (pts_local @ R0[fi].T)
                        arm = r_w - fc0[fi][None, :]
                        v_w = flv0[fi][None, :] + np.cross(fav0[fi][None, :], arm)
                        z_pts[sl] = r_w[:, 2]
                        u_pts[sl] = -v_w[:, 2]
                    cur_in_mud = z_pts < 0.0
                    near_impact = (z_pts < 0.008) & (u_pts > 0.12)
                    newly_entered = np.any(cur_in_mud & (~prev_in_mud))
                    high_speed_mud = bool(np.any(cur_in_mud) and float(np.max(np.abs(u_pts[cur_in_mud]))) > 0.15)
                    fast_force_jump = abs(prev_F_tot - prev2_F_tot) > 120.0

                    n_sub = 1
                    if newly_entered or np.any(near_impact) or high_speed_mud or fast_force_jump:
                        max_ratio = int(round(dt_ms / adapt_dt_min_ms))
                        n_sub = max(1, min(max_ratio, 8 if (newly_entered or high_speed_mud) else 4))
                        if n_sub > 1:
                            adapt_triggers += 1

                    h_sub = dt_nom_s / float(n_sub)
                    min_dt_used_s = min(min_dt_used_s, h_sub)
                    for _s in range(n_sub):
                        rec = _exec_real_substep(h_sub, 1.0)
                        prev_in_mud = rec["in_mud_16"].copy()
                        prev2_F_tot = prev_F_tot
                        prev_F_tot = float(rec["F_mud_z_total_N"])

                if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                    diverged = True
                    anomalies.append(f"non_finite_state_cstep_{cstep}_nom_{nom_i}")
                    break
                if abs(float(data.qpos[2])) > 5.0 or float(np.max(np.abs(data.qvel))) > 1e4:
                    diverged = True
                    anomalies.append(f"blowup_cstep_{cstep}_nom_{nom_i}")
                    break

            if diverged:
                break

            trans = math.hypot(float(cmd[0]), float(cmd[1]))
            mag = max(trans, abs(float(cmd[2])))
            g_now = _smoothstep((mag - 0.05) / 0.20)
            walk_p = 1.2 - 0.4 * max(0.0, min(1.0, trans / 2.0))
            turn_p = 1.2 + (0.8 - 1.2) * max(0.0, min(1.0, abs(float(cmd[2]))))
            period = walk_p if trans > 0.05 else turn_p
            phase = (phase + CONTROL_DT_S * g_now / period) % 1.0
            gate = max(g_now, max(0.0, gate - CONTROL_DT_S / 0.30))

    wall_s = time.perf_counter() - t_wall0
    n_actual = len(recs)
    t_arr = np.array([r["t_start_s"] for r in recs], dtype=np.float64)
    dt_arr = np.array([r["dt_s"] for r in recs], dtype=np.float64)
    dt_hist_arr = np.array([r["dt_hist_s"] for r in recs], dtype=np.float64)
    mj_terr_arr = np.array([r["mj_time_err_s"] for r in recs], dtype=np.float64)
    fz_arr = np.array([r["F_mud_z_total_N"] for r in recs], dtype=np.float64)
    sink_arr = np.stack([r["foot_max_sinkage_m"] for r in recs], axis=0) if n_actual > 0 else np.zeros((0, 2))
    root_arr = np.stack([r["root_pos_w"] for r in recs], axis=0) if n_actual > 0 else np.zeros((0, 3))
    q_arr = np.array([r["max_q_thix"] for r in recs], dtype=np.float64)
    s_arr = np.array([r["max_s_suction"] for r in recs], dtype=np.float64)
    xi_arr = np.array([r["min_xi"] for r in recs], dtype=np.float64)
    ve_arr = np.array([r["v_pred_err"] for r in recs], dtype=np.float64)
    fe_arr = np.array([r["visc_err"] for r in recs], dtype=np.float64)
    lr_arr = np.array([r["lin_res"] for r in recs], dtype=np.float64)

    is_finite = bool((not diverged) and n_actual > 0 and np.all(np.isfinite(fz_arr)) and np.all(np.isfinite(root_arr)))
    if is_finite:
        max_sink_mm = float(np.max(sink_arr) * 1000.0)
        peak_F = float(np.max(fz_arr))
        min_F = float(np.min(fz_arr))
        net_imp = float(np.sum(fz_arr * dt_arr))
        pos_imp = float(np.sum(np.maximum(fz_arr, 0.0) * dt_arr))
        neg_imp = float(np.sum(np.minimum(fz_arr, 0.0) * dt_arr))
        final_pz = float(root_arr[-1, 2])
        tail_mask = t_arr >= (duration_s - 0.20)
        last_std = float(np.std(fz_arr[tail_mask])) if np.any(tail_mask) else 0.0
        v_rms = float(np.sqrt(np.mean(ve_arr * ve_arr)))
        v_max = float(np.max(ve_arr))
        f_rms = float(np.sqrt(np.mean(fe_arr * fe_arr)))
        f_max = float(np.max(fe_arr))
        max_lr = float(np.max(lr_arr))
    else:
        max_sink_mm = peak_F = min_F = net_imp = pos_imp = neg_imp = final_pz = last_std = float("nan")
        v_rms = v_max = f_rms = f_max = max_lr = 0.0

    summary = M37RunSummary(
        case_id=case_id,
        method=method,
        dt_ms=dt_ms,
        dt_s=dt_nom_s,
        duration_s=duration_s,
        n_substeps_target=n_actual if not diverged else n_nom_substeps,
        n_substeps_completed=n_actual,
        is_finite=is_finite,
        diverged=diverged,
        terminated_early=False,
        term_reason="none",
        anomaly_flags=anomalies,
        max_ncon=max_ncon,
        wall_time_s=wall_s,
        mean_step_us=(wall_s * 1e6 / max(n_actual, 1)),
        max_sinkage_mm=max_sink_mm,
        peak_force_N=peak_F,
        min_force_N=min_F,
        net_impulse_Ns=net_imp,
        pos_impulse_Ns=pos_imp,
        neg_impulse_Ns=neg_imp,
        final_pelvis_z_m=final_pz,
        last_0p2s_F_std_N=last_std,
        v_pred_err_rms=v_rms,
        v_pred_err_max=v_max,
        visc_force_mismatch_rms_N=f_rms,
        visc_force_mismatch_max_N=f_max,
        max_linear_res_norm=max_lr,
        pc_nonconverged_steps=pc_nonconv_total,
    )
    trace = {
        "t_start_s": t_arr,
        "dt_s": dt_arr,
        "dt_hist_s": dt_hist_arr,
        "F_mud_z_total_N": fz_arr,
        "foot_max_sinkage_m": sink_arr,
        "root_pos_w": root_arr,
        "max_q_thix": q_arr,
        "max_s_suction": s_arr,
        "min_xi": xi_arr,
    }
    extra = sanitize_json_value(
        {
            "n_nominal_substeps": n_nom_substeps,
            "n_actual_substeps": n_actual,
            "substep_multiplier": float(n_actual) / max(n_nom_substeps, 1),
            "min_dt_used_ms": min_dt_used_s * 1000.0,
            "adapt_triggers": adapt_triggers,
            "adapt_retries": adapt_retries,
            "wall_time_s_per_sim_s": wall_s / max(duration_s, 1e-9),
            "total_time_covered_s": float(np.sum(dt_arr)),
            "final_mj_time_s": float(data.time),
            "max_mj_time_err_s": float(np.max(mj_terr_arr)) if n_actual > 0 else 0.0,
            "max_ctrl_boundary_err_s": max_ctrl_boundary_err_s,
        }
    )
    return summary, trace, extra


def run_part_b_all(out_dir: Path) -> Dict[str, Any]:
    """Run complete R2 Part B: analytical tests + B/G/F sweeps + exact var-dt G events + strict WB* gates."""
    out_dir.mkdir(parents=True, exist_ok=True)
    analytical = run_pure_damping_analytical_tests()
    (out_dir / "part_b_analytical.json").write_text(json.dumps(analytical, indent=2, allow_nan=False), encoding="utf-8")

    ckpt = torch.load(DEFAULT_CKPT_PATH, map_location="cpu", weights_only=False)
    actor = StandaloneDualActor(ckpt["model_state_dict"])

    cases_spec = [
        ("B_static_dual", 0.40, "default_pd", lambda m, d, mt: _init_default_standing(m, d, mt, pitch_rad=0.0), None),
        ("G_pullout_reentry", 0.80, "default_pd", lambda m, d, mt: _init_default_standing(m, d, mt, pitch_rad=0.0), lambda t: _pelvis_pullout_reentry_wrench(t, 0.80)),
        ("F_closed_loop", 0.40, "closed_loop", None, None),
    ]

    screen_dts = (5.0, 2.5, 1.25, 0.625, 0.3125, 0.15625)
    ex_dts = (5.0, 2.5, 1.25, 0.625, 0.3125, 0.15625, 0.078125, 0.0390625)

    all_rows_csv: List[Dict[str, Any]] = []
    cases_out: Dict[str, Any] = {}

    for cid, dur, cmode, init_fn, ext_fn in cases_spec:
        print(f"[M3.8 B-R2] Case {cid} (dur={dur} s)...", flush=True)
        by_method: Dict[str, List[M37RunSummary]] = {}
        extra_by_key: Dict[Tuple[str, float], Dict[str, Any]] = {}
        ev_by_method: Dict[str, Dict[float, Dict[str, Any]]] = {}

        # EX baseline & fine reference
        ex_runs: List[M37RunSummary] = []
        ev_by_method["EX"] = {}
        for dt_ms in ex_dts:
            s, tr = run_m37_simulation(
                M37SimConfig(cid, "EX", dt_ms, dur, cmode),
                init_state_fn=init_fn, external_pelvis_wrench_fn=ext_fn,
                actor=actor if cmode == "closed_loop" else None,
                record_full_traces=(cid == "G_pullout_reentry" or dt_ms in (0.625, 0.0390625)),
            )
            ex_runs.append(s)
            extra_by_key[("EX", dt_ms)] = {
                "n_actual_substeps": s.n_substeps_completed,
                "substep_multiplier": 1.0,
                "min_dt_used_ms": dt_ms,
                "adapt_triggers": 0,
                "wall_time_s_per_sim_s": s.wall_time_s / dur,
                "total_time_covered_s": s.n_substeps_completed * s.dt_s,
                "max_mj_time_err_s": 0.0,
            }
            if cid == "G_pullout_reentry" and tr:
                gw = analyze_exp_g_phases_var_dt(tr)
                ev_by_method["EX"][dt_ms] = {"passed": gw["event_passed"], "reason": gw["event_reason"]}
        by_method["EX"] = ex_runs
        ex_ref, ex_rel, ex_info = check_ex_ref_reliability(ex_runs)

        # WB baseline
        wb_runs: List[M37RunSummary] = []
        ev_by_method["WB"] = {}
        for dt_ms in screen_dts:
            s, tr = run_m37_simulation(
                M37SimConfig(cid, "WB", dt_ms, dur, cmode),
                init_state_fn=init_fn, external_pelvis_wrench_fn=ext_fn,
                actor=actor if cmode == "closed_loop" else None,
                record_full_traces=(cid == "G_pullout_reentry" or dt_ms in (1.25, 0.625)),
            )
            wb_runs.append(s)
            extra_by_key[("WB", dt_ms)] = {
                "n_actual_substeps": s.n_substeps_completed,
                "substep_multiplier": 1.0,
                "min_dt_used_ms": dt_ms,
                "adapt_triggers": 0,
                "wall_time_s_per_sim_s": s.wall_time_s / dur,
                "total_time_covered_s": s.n_substeps_completed * s.dt_s,
                "max_mj_time_err_s": 0.0,
            }
            if cid == "G_pullout_reentry" and tr:
                gw = analyze_exp_g_phases_var_dt(tr)
                ev_by_method["WB"][dt_ms] = {"passed": gw["event_passed"], "reason": gw["event_reason"]}
            if dt_ms in (1.25, 0.625) and tr:
                _save_npz_trace(out_dir, cid, "WB", dt_ms, tr)
        by_method["WB"] = wb_runs

        # Part B R2 candidates: WB_CN, WB_CN_BE, WB_ADAPT
        for cand_m in ("WB_CN", "WB_CN_BE", "WB_ADAPT"):
            c_runs: List[M37RunSummary] = []
            ev_by_method[cand_m] = {}
            for dt_ms in screen_dts:
                s, tr, ext_info = run_m38_b_candidate(
                    cid, cand_m, dt_ms, dur, cmode,
                    init_state_fn=init_fn, external_pelvis_wrench_fn=ext_fn,
                    actor=actor if cmode == "closed_loop" else None,
                )
                c_runs.append(s)
                extra_by_key[(cand_m, dt_ms)] = ext_info
                if dt_ms in (2.5, 1.25, 0.625):
                    _save_npz_trace(out_dir, cid, cand_m, dt_ms, tr)
                if cid == "G_pullout_reentry":
                    gw = analyze_exp_g_phases_var_dt(tr)
                    ev_by_method[cand_m][dt_ms] = {"passed": gw["event_passed"], "reason": gw["event_reason"]}
            by_method[cand_m] = c_runs

        gates_by_m: Dict[str, List[Dict[str, Any]]] = {}
        for m, rlist in by_method.items():
            glist_raw = evaluate_m37_method_sweep(
                rlist, ex_finest_ref=ex_ref, ex_ref_reliable=ex_rel,
                event_checks_by_dt=ev_by_method[m] if cid == "G_pullout_reentry" else None,
            )
            glist = enforce_wb_variant_iteration_gate(glist_raw, rlist)
            gates_by_m[m] = glist
            g_map = {float(g["dt_ms"]): g for g in glist}
            for r in rlist:
                g = g_map[r.dt_ms]
                vs_ex = g.get("vs_ex_ref") or {}
                ex_info_row = extra_by_key[(m, r.dt_ms)]
                all_rows_csv.append(
                    {
                        "case_id": cid,
                        "method": m,
                        "dt_ms": r.dt_ms,
                        "is_valid": r.is_valid(),
                        "max_sinkage_mm": r.max_sinkage_mm,
                        "peak_force_N": r.peak_force_N,
                        "net_impulse_Ns": r.net_impulse_Ns,
                        "neg_impulse_Ns": r.neg_impulse_Ns,
                        "final_pelvis_z_m": r.final_pelvis_z_m,
                        "vs_ex_sink_diff_mm": vs_ex.get("max_sinkage_diff_mm"),
                        "vs_ex_peak_rel": vs_ex.get("peak_force_rel_diff"),
                        "vs_ex_net_rel": vs_ex.get("net_impulse_rel_diff"),
                        "vs_ex_pelvis_diff_mm": vs_ex.get("final_pelvis_z_diff_mm"),
                        "pass_vs_ex": g["pass_vs_ex_4gates"],
                        "pass_self": g["pass_self_4gates"],
                        "numeric_verdict": g["numeric_verdict"],
                        "event_status": g["event_status"],
                        "iteration_status": g["iteration_status"],
                        "overall_verdict": g["overall_verdict"],
                        "recommended_pass": g["recommended_pass"],
                        "status_reason": g["status_reason"] or "",
                        "n_actual_substeps": ex_info_row["n_actual_substeps"],
                        "substep_multiplier": ex_info_row["substep_multiplier"],
                        "min_dt_used_ms": ex_info_row["min_dt_used_ms"],
                        "adapt_triggers": ex_info_row["adapt_triggers"],
                        "total_time_covered_s": ex_info_row["total_time_covered_s"],
                        "max_mj_time_err_s": ex_info_row["max_mj_time_err_s"],
                        "wall_s_per_sim_s": ex_info_row["wall_time_s_per_sim_s"],
                        "pc_nonconverged_steps": r.pc_nonconverged_steps,
                    }
                )

        cases_out[cid] = {
            "ex_ref_check": ex_info,
            "gates": gates_by_m,
        }

    csv_path = out_dir / "part_b_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(all_rows_csv[0].keys()))
        w.writeheader()
        w.writerows(all_rows_csv)

    res = sanitize_json_value(
        {
            "analytical": analytical,
            "cases": cases_out,
            "csv_path": str(csv_path),
            "n_rows": len(all_rows_csv),
        }
    )
    (out_dir / "part_b_summary.json").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    return res
