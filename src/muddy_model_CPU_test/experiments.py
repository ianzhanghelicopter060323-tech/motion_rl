"""Run all E1 CPU verification experiments (V, H1, H2, H3) and export CSVs, plots, and JSON summary.

Usage:
    python3 experiments.py [--output-dir DIR] [--data-dir DIR]
"""

import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import (
    CombinedMud3DModel,
    HorizontalLineModel,
    ScalarMudChannel,
    VerticalD4AModel,
    gate_H,
)
from params import FootGeometry, TABLE_S1_VERTICAL, TABLE_S2_HORIZONTAL, UnresolvedAssumptions


DEFAULT_OUT_DIR = "/home/ian/motion_rl/runs/muddy_model_CPU_results"
DEFAULT_DATA_DIR = "/home/ian/motion_rl/docs/patent/muddy_walk/1-env_model/e1-trajectory"


def _write_csv(path: str, fieldnames: List[str], rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _half_cosine(t: float, t0: float, t1: float, z0: float, z1: float) -> Tuple[float, float]:
    T = t1 - t0
    tau = (t - t0) / T
    z = z0 + 0.5 * (z1 - z0) * (1.0 - math.cos(math.pi * tau))
    u = 0.5 * (z1 - z0) * (math.pi / T) * math.sin(math.pi * tau)
    return z, u


# ---------------------------------------------------------------------------
# Experiment V: Vertical D4-A baseline, pause-repush-retract, step convergence, repeat
# ---------------------------------------------------------------------------
def _eval_v1_traj(t: float) -> Tuple[float, float]:
    if t <= 0.0:
        return 0.0, 0.0
    if t <= 1.0:
        return _half_cosine(t, 0.0, 1.0, 0.0, 0.020)
    if t <= 7.0:
        return 0.020, 0.0
    if t <= 8.0:
        return _half_cosine(t, 7.0, 8.0, 0.020, 0.0)
    return 0.0, 0.0


def _eval_v2_traj(t: float) -> Tuple[float, float]:
    knots = [
        (0.0, 0.0), (1.0, 0.020), (7.0, 0.020), (7.5, 0.010),
        (8.0, 0.010), (8.5, 0.016), (9.5, 0.0),
    ]
    if t <= 0.0:
        return 0.0, 0.0
    for i in range(len(knots) - 1):
        t0, z0 = knots[i]
        t1, z1 = knots[i + 1]
        if t <= t1:
            if abs(z1 - z0) < 1e-15:
                return z0, 0.0
            return _half_cosine(t, t0, t1, z0, z1)
    return 0.0, 0.0


def run_exp_V(out_dir: str) -> Dict:
    foot = FootGeometry()
    S = foot.area
    assump = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)
    step_ms_list = [5.0, 2.5, 1.25]

    v1_summary = []
    v1_curves = {}

    for W in [25, 35]:
        p = TABLE_S1_VERTICAL[W]
        for dt_ms in step_ms_list:
            h = dt_ms * 1e-3
            m = VerticalD4AModel(p, foot, assump, sigma_Y_mode="table")
            N_contact = int(round(8.0 / h))
            ts, zs, us, Fzs, fbs, fths, fss, sides = [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], ["contact_start"]
            left_out_8 = None
            release_t = None

            for k in range(N_contact):
                t0, t1 = k * h, (k + 1) * h
                tm = 0.5 * (t0 + t1)
                z0, u0 = _eval_v1_traj(t0)
                z1, u1 = _eval_v1_traj(t1)
                zm, um = _eval_v1_traj(tm)
                Fz, out, left_out = m.step(z0, u0, z1, u1, h, z_mid=zm, u_mid=um)
                if left_out is not None and release_t is None:
                    left_out_8 = left_out
                    release_t = t1
                    ts.append(t1); zs.append(z1); us.append(u1)
                    Fzs.append(S * left_out.sigma_tot)
                    fbs.append(S * left_out.sigma_b)
                    fths.append(S * left_out.sigma_th)
                    fss.append(S * left_out.sigma_s_gated)
                    sides.append("release_left_limit")
                else:
                    ts.append(t1); zs.append(z1); us.append(u1)
                    Fzs.append(Fz)
                    fbs.append(S * out.sigma_b)
                    fths.append(S * out.sigma_th)
                    fss.append(S * out.sigma_s_gated)
                    sides.append("contact")

            F_arr = np.array(Fzs)
            u_arr = np.array(us)
            J_neg = float(np.sum(0.5 * (np.maximum(0.0, -F_arr[:-1]) + np.maximum(0.0, -F_arr[1:])) * h))
            W_work = float(np.sum(-0.5 * (F_arr[:-1] * u_arr[:-1] + F_arr[1:] * u_arr[1:]) * h))

            v1_summary.append({
                "water_pct": W,
                "dt_ms": dt_ms,
                "max_Fz_N": round(float(np.max(F_arr)), 6),
                "min_Fz_N": round(float(np.min(F_arr)), 6),
                "J_neg_Ns": round(J_neg, 6),
                "work_J": round(W_work, 6),
                "Fz_release_left_N": round(S * left_out_8.sigma_tot, 6) if left_out_8 is not None else None,
                "Fth_release_left_N": round(S * left_out_8.sigma_th, 6) if left_out_8 is not None else None,
                "Fs_release_left_N": round(S * left_out_8.sigma_s_gated, 6) if left_out_8 is not None else None,
                "release_time_s": round(float(release_t), 6) if release_t is not None else None,
            })

            if abs(dt_ms - 1.25) < 1e-9:
                # Full 6401 points (0.0 .. 8.0s at 1.25ms, with exact left-limit components at 8.0^-)
                rows = [
                    {
                        "t_s": round(ts[i], 6), "event_side": sides[i], "z_m": zs[i], "u_mps": us[i],
                        "Fz_N": Fzs[i], "Fb_N": fbs[i], "Fth_N": fths[i], "Fs_gated_N": fss[i],
                    }
                    for i in range(len(ts))
                ]
                _write_csv(
                    os.path.join(out_dir, f"v1_vertical_W{W}_1p25ms.csv"),
                    ["t_s", "event_side", "z_m", "u_mps", "Fz_N", "Fb_N", "Fth_N", "Fs_gated_N"],
                    rows,
                )
                v1_curves[W] = (np.array(ts), F_arr, np.array(fbs), np.array(fths), np.array(fss))

    _write_csv(
        os.path.join(out_dir, "v1_step_convergence.csv"),
        ["water_pct", "dt_ms", "max_Fz_N", "min_Fz_N", "J_neg_Ns", "work_J",
         "Fz_release_left_N", "Fth_release_left_N", "Fs_release_left_N", "release_time_s"],
        v1_summary,
    )

    # V2: Pause-repush-retract
    v2_summary = []
    h2 = 1.25e-3
    N2 = int(round(9.5 / h2))
    for W in [25, 35]:
        p = TABLE_S1_VERTICAL[W]
        m = VerticalD4AModel(p, foot, assump, sigma_Y_mode="table")
        Fzs, us = [0.0], [0.0]
        s_before_pause = s_after_pause = s_after_repush = None
        Fz_left_end = None
        for k in range(N2):
            t0, t1 = k * h2, (k + 1) * h2
            tm = 0.5 * (t0 + t1)
            z0, u0 = _eval_v2_traj(t0); z1, u1 = _eval_v2_traj(t1); zm, um = _eval_v2_traj(tm)
            Fz, out, left_out = m.step(z0, u0, z1, u1, h2, z_mid=zm, u_mid=um)
            if abs(t1 - 7.5) < 1e-9:
                s_before_pause = out.s
            if abs(t1 - 8.0) < 1e-9:
                s_after_pause = out.s
            if abs(t1 - 8.5) < 1e-9:
                s_after_repush = out.s
            if left_out is not None:
                Fz_left_end = S * left_out.sigma_tot
                Fzs.append(Fz_left_end)
            else:
                Fzs.append(Fz)
            us.append(u1)
        F_arr, u_arr = np.array(Fzs), np.array(us)
        J_neg = float(np.sum(0.5 * (np.maximum(0.0, -F_arr[:-1]) + np.maximum(0.0, -F_arr[1:])) * h2))
        W_work = float(np.sum(-0.5 * (F_arr[:-1] * u_arr[:-1] + F_arr[1:] * u_arr[1:]) * h2))
        v2_summary.append({
            "water_pct": W,
            "s_before_pause_Pa": round(float(s_before_pause), 4),
            "s_after_pause_Pa": round(float(s_after_pause), 4),
            "s_after_repush_Pa": round(float(s_after_repush), 4),
            "Fz_release_left_N": round(float(Fz_left_end), 4),
            "J_neg_Ns": round(J_neg, 5),
            "work_J": round(W_work, 5),
        })
    _write_csv(
        os.path.join(out_dir, "v2_pause_repush_retract.csv"),
        ["water_pct", "s_before_pause_Pa", "s_after_pause_Pa", "s_after_repush_Pa",
         "Fz_release_left_N", "J_neg_Ns", "work_J"],
        v2_summary,
    )

    # V3: Fresh-mud 3-cycle repeat
    v3_rows = []
    h3 = 2.5e-3
    m3 = VerticalD4AModel(TABLE_S1_VERTICAL[25], foot, assump, sigma_Y_mode="table")
    for cyc in range(1, 4):
        for _ in range(int(round(0.5 / h3))):
            Fz_air, out_air, _ = m3.step(0.0, 0.0, 0.0, 0.0, h3)
            assert Fz_air == 0.0 and not out_air.in_contact
        Fzs, us = [0.0], [0.0]
        N_c = int(round(8.0 / h3))
        for k in range(N_c):
            t0, t1 = k * h3, (k + 1) * h3
            tm = 0.5 * (t0 + t1)
            z0, u0 = _eval_v1_traj(t0); z1, u1 = _eval_v1_traj(t1); zm, um = _eval_v1_traj(tm)
            Fz, _, left_out = m3.step(z0, u0, z1, u1, h3, z_mid=zm, u_mid=um)
            Fzs.append(S * left_out.sigma_tot if left_out is not None else Fz)
            us.append(u1)
        F_arr, u_arr = np.array(Fzs), np.array(us)
        W_cyc = float(np.sum(-0.5 * (F_arr[:-1] * u_arr[:-1] + F_arr[1:] * u_arr[1:]) * h3))
        J_cyc = float(np.sum(0.5 * (np.maximum(0.0, -F_arr[:-1]) + np.maximum(0.0, -F_arr[1:])) * h3))
        v3_rows.append({"cycle": cyc, "max_Fz_N": round(float(np.max(F_arr)), 6),
                        "min_Fz_N": round(float(np.min(F_arr)), 6), "J_neg_Ns": round(J_cyc, 6),
                        "work_J": round(W_cyc, 6)})
    _write_csv(os.path.join(out_dir, "v3_repeat_cycles.csv"),
               ["cycle", "max_Fz_N", "min_Fz_N", "J_neg_Ns", "work_J"], v3_rows)

    # Plot V1 (with exact left-limit components at t=8^-)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for idx, W in enumerate([25, 35]):
        t, Fz, Fb, Fth, Fs = v1_curves[W]
        ax = axes[idx]
        ax.plot(t, Fz, label="Total Fz", lw=2.0, color="#1f77b4")
        ax.plot(t, Fb, label="Immediate Fb", ls="--", lw=1.2, color="#2ca02c")
        ax.plot(t, Fth, label="Thixotropic Fth", ls=":", lw=1.4, color="#ff7f0e")
        ax.plot(t, Fs, label="Gated Suction Fs", ls="-.", lw=1.2, color="#d62728")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"Vertical D4-A Synthetic Benchmark (W={W}%, dt=1.25ms)")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Force (N)")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_V1_vertical_components.png"))
    plt.close(fig)

    return {"v1_summary": v1_summary, "v2_summary": v2_summary, "v3_repeat": v3_rows}


# ---------------------------------------------------------------------------
# Experiment H1: plate8.csv power-law comparison & cross-validation
# ---------------------------------------------------------------------------
def _fit_log_power_law(d_m: np.ndarray, sig_Pa: np.ndarray, fixed_n=None) -> Tuple[float, float]:
    x = np.log(d_m)
    y = np.log(sig_Pa)
    if fixed_n is not None:
        n = float(fixed_n)
        logK = float(np.mean(y - n * x))
        return math.exp(logK), n
    A = np.vstack([np.ones_like(x), x]).T
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    return math.exp(float(coef[0])), float(coef[1])


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    res = y_pred - y_true
    rmse = float(np.sqrt(np.mean(res ** 2)))
    mae = float(np.mean(np.abs(res)))
    mre_pct = float(np.mean(np.abs(res) / y_true) * 100.0)
    return {"rmse_Pa": round(rmse, 2), "mae_Pa": round(mae, 2), "mre_pct": round(mre_pct, 2)}


def run_exp_H1(out_dir: str, data_dir: str) -> Dict:
    plate8_path = os.path.join(data_dir, "plate8.csv")
    d_mm, sig_Pa = [], []
    with open(plate8_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d_mm.append(float(row["mm"]))
            sig_Pa.append(float(row["stress_Pa"]))
    d_mm = np.array(d_mm); d_m = d_mm * 1e-3; sig_Pa = np.array(sig_Pa)
    N = len(d_m)

    candidates = [
        ("fixed_n_0.12_tableS2", 0.12, "No (Table S2 prior)"),
        ("fixed_n_0.412_fit8line", 0.412, "Yes (full-figure dashed line)"),
        ("fixed_n_0.493_fullscatter", 0.493, "Yes (full plate8 scatter)"),
        ("free_n_refit", None, "No (refit inside each fold)"),
    ]

    in_sample_rows, residual_rows, loocv_rows, group3_rows = [], [], [], []
    order = np.argsort(d_m)
    groups = [order[0:4], order[4:8], order[8:12]]
    preds_in_sample = {}

    for label, fn, leak_flag in candidates:
        K_full, n_full = _fit_log_power_law(d_m, sig_Pa, fixed_n=fn)
        y_hat = K_full * (d_m ** n_full)
        preds_in_sample[label] = (K_full, n_full, y_hat)
        in_sample_rows.append({
            "model": label, "n_used": round(n_full, 4), "K_Pa_per_m_n": round(K_full, 2),
            "leakage_note": leak_flag, **_metrics(sig_Pa, y_hat),
        })
        for i in range(N):
            residual_rows.append({
                "model": label, "d_mm": round(float(d_mm[i]), 3), "d_m": round(float(d_m[i]), 6),
                "obs_Pa": round(float(sig_Pa[i]), 2), "pred_Pa": round(float(y_hat[i]), 2),
                "residual_Pa": round(float(y_hat[i] - sig_Pa[i]), 2),
                "rel_err_pct": round(float((y_hat[i] - sig_Pa[i]) / sig_Pa[i] * 100.0), 2),
            })

        loo_preds = np.zeros(N); loo_ns = []
        for i in range(N):
            mask = np.ones(N, dtype=bool); mask[i] = False
            Kf, nf = _fit_log_power_law(d_m[mask], sig_Pa[mask], fixed_n=fn)
            loo_preds[i] = Kf * (d_m[i] ** nf); loo_ns.append(nf)
        loocv_rows.append({
            "model": label, "n_fold_mean": round(float(np.mean(loo_ns)), 4),
            "n_fold_std": round(float(np.std(loo_ns)), 4), "leakage_note": leak_flag,
            **_metrics(sig_Pa, loo_preds),
        })

        grp_preds = np.zeros(N); grp_ns = []
        for g_idx in groups:
            mask = np.ones(N, dtype=bool); mask[g_idx] = False
            Kf, nf = _fit_log_power_law(d_m[mask], sig_Pa[mask], fixed_n=fn)
            grp_preds[g_idx] = Kf * (d_m[g_idx] ** nf); grp_ns.append(nf)
        group3_rows.append({
            "model": label, "n_fold_mean": round(float(np.mean(grp_ns)), 4),
            "n_fold_std": round(float(np.std(grp_ns)), 4), "leakage_note": leak_flag,
            **_metrics(sig_Pa, grp_preds),
        })

    _write_csv(os.path.join(out_dir, "h1_plate8_insample.csv"),
               ["model", "n_used", "K_Pa_per_m_n", "leakage_note", "rmse_Pa", "mae_Pa", "mre_pct"], in_sample_rows)
    _write_csv(os.path.join(out_dir, "h1_plate8_residuals.csv"),
               ["model", "d_mm", "d_m", "obs_Pa", "pred_Pa", "residual_Pa", "rel_err_pct"], residual_rows)
    _write_csv(os.path.join(out_dir, "h1_plate8_loocv.csv"),
               ["model", "n_fold_mean", "n_fold_std", "leakage_note", "rmse_Pa", "mae_Pa", "mre_pct"], loocv_rows)
    _write_csv(os.path.join(out_dir, "h1_plate8_spatial3fold.csv"),
               ["model", "n_fold_mean", "n_fold_std", "leakage_note", "rmse_Pa", "mae_Pa", "mre_pct"], group3_rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    d_grid = np.linspace(0.008, 0.115, 200)
    axes[0].scatter(d_mm, sig_Pa / 1e3, color="k", s=36, zorder=5, label="plate8.csv (Fig.8b)")
    styles = {"fixed_n_0.12_tableS2": ("#d62728", "--", "n=0.12 (Table S2)"),
              "fixed_n_0.412_fit8line": ("#ff7f0e", "-.", "n=0.412 (fit8, leak)"),
              "fixed_n_0.493_fullscatter": ("#2ca02c", ":", "n=0.493 (full, leak)"),
              "free_n_refit": ("#1f77b4", "-", "Free n (log-OLS)")}
    for label, (col, ls, leg) in styles.items():
        K, n, y_hat = preds_in_sample[label]
        axes[0].plot(d_grid * 1e3, K * (d_grid ** n) / 1e3, color=col, ls=ls, lw=1.8, label=f"{leg} (n={n:.3f})")
        axes[1].plot(d_mm, (y_hat - sig_Pa) / 1e3, marker="o", color=col, ls=ls, lw=1.2, ms=4, label=leg)
    axes[0].set_title("H1: plate8.csv Power-Law Fits (mm -> m, Pa)")
    axes[0].set_xlabel("Displacement (mm)"); axes[0].set_ylabel("Stress (kPa)")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    axes[1].axhline(0, color="k", lw=0.7)
    axes[1].set_title("H1: In-Sample Residuals (Pred - Obs)")
    axes[1].set_xlabel("Displacement (mm)"); axes[1].set_ylabel("Residual (kPa)")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_H1_plate8_fits.png"))
    plt.close(fig)

    return {"insample": in_sample_rows, "loocv": loocv_rows, "spatial3fold": group3_rows}


# ---------------------------------------------------------------------------
# Experiment H2: Piecewise one-sided integration for linear push-hold-retract
# ---------------------------------------------------------------------------
def _run_h2_single(y_mode: str, dt_ms: float = 0.5, export_rows: bool = False):
    """Integrate H2 in 3 strictly one-sided segments: [0+,1-], [1+,5-], [5+,6-]."""
    p_h = TABLE_S2_HORIZONTAL[25]
    assump = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)
    h = dt_ms * 1e-3
    d_max = 0.5 * assump.Lc  # 0.040 m
    A_ref = 0.02 * 0.08      # 0.0016 m^2 (z=20mm, L=80mm)

    ch = ScalarMudChannel(p_h, assump, sigma_Y_mode=y_mode)
    # Segment definitions: (t0, t1, d_start, d_end, u_const, seg_name)
    segments = [
        (0.0, 1.0, 0.0, d_max, +d_max, "push"),
        (1.0, 5.0, d_max, d_max, 0.0, "hold"),
        (5.0, 6.0, d_max, 0.0, -d_max, "retract"),
    ]

    ts_plot, ds_plot, sigs_plot = [], [], []
    csv_rows = []
    J_neg_sig_Pa_s = 0.0
    work_J = 0.0
    sig_push_end = sig_hold_end = sig_ret_start = sig_origin_left = None
    peak_pos = -1e30
    peak_neg = 1e30

    for t_s, t_e, d_s, d_e, u_c, seg_name in segments:
        n_steps = int(round((t_e - t_s) / h))
        # Exact right-limit at segment start t_s^+ (power-law endpoint handled by sub-step midpoint / exact start)
        if seg_name == "push":
            # At t=0^+, in fresh contact: xi=1, q=0, s=0, d=0 -> sigma_b=0, sigma_th=eta_inf*r
            ch.state.in_contact = True
            start_out = ch.eval_current_stress(d_s, u_c, in_contact=True)
        else:
            start_out = ch.eval_current_stress(d_s, u_c, in_contact=True)
            if seg_name == "retract":
                sig_ret_start = start_out.sigma_tot

        prev_out = start_out
        if export_rows:
            csv_rows.append({
                "t_s": round(t_s, 6), "event_side": f"{seg_name}_start_right",
                "d_m": d_s, "u_mps": u_c,
                "sigma_b_Pa": start_out.sigma_b, "sigma_th_Pa": start_out.sigma_th,
                "sigma_s_raw_Pa": start_out.sigma_s_raw, "sigma_s_gated_Pa": start_out.sigma_s_gated,
                "sigma_tot_Pa": start_out.sigma_tot,
                "power_ref_W": -A_ref * start_out.sigma_tot * u_c,
            })
        ts_plot.append(t_s); ds_plot.append(d_s); sigs_plot.append(start_out.sigma_tot)
        peak_pos = max(peak_pos, start_out.sigma_tot)
        peak_neg = min(peak_neg, start_out.sigma_tot)

        for k in range(n_steps):
            tk0 = t_s + k * h
            tk1 = t_s + (k + 1) * h
            dk0 = d_s + (d_e - d_s) * (k / n_steps)
            dk1 = d_s + (d_e - d_s) * ((k + 1) / n_steps)
            dkm = 0.5 * (dk0 + dk1)
            out, _ = ch.step(dk0, u_c, dk1, u_c, h, d_mid=dkm, u_mid=u_c, release_on_zero=False)

            # Exact analytical integral of sigma_b = alpha * (d/Lc)^n over [dk0, dk1] eliminates
            # power-law endpoint quadrature error near d = 0 (n = 0.12 has infinite slope at d = 0)
            if abs(u_c) > 0.0:
                g0_s = max(0.0, dk0 / assump.Lc)
                g1_s = max(0.0, dk1 / assump.Lc)
                # int_{tk0}^{tk1} alpha * gamma(t)^n dt = alpha * h * (g1^(n+1) - g0^(n+1)) / ((n+1)*(g1 - g0))
                int_sb = p_h.alpha * h * (g1_s ** (p_h.n + 1.0) - g0_s ** (p_h.n + 1.0)) / (
                    (p_h.n + 1.0) * (g1_s - g0_s)
                )
                int_other = 0.5 * (
                    (prev_out.sigma_th + prev_out.sigma_s_gated)
                    + (out.sigma_th + out.sigma_s_gated)
                ) * h
                work_J += -A_ref * u_c * (int_sb + int_other)

            # Negative stress-time integral (exact crossing split if sign changes inside step)
            s0_t, s1_t = prev_out.sigma_tot, out.sigma_tot
            if s0_t <= 0.0 and s1_t <= 0.0:
                J_neg_sig_Pa_s += -0.5 * (s0_t + s1_t) * h
            elif s0_t < 0.0 and s1_t > 0.0:
                h_neg = h * (-s0_t) / (s1_t - s0_t)
                J_neg_sig_Pa_s += -0.5 * s0_t * h_neg
            elif s0_t > 0.0 and s1_t < 0.0:
                h_neg = h * (-s1_t) / (s0_t - s1_t)
                J_neg_sig_Pa_s += -0.5 * s1_t * h_neg

            peak_pos = max(peak_pos, out.sigma_tot)
            peak_neg = min(peak_neg, out.sigma_tot)
            prev_out = out

            is_seg_end = (k == n_steps - 1)
            if export_rows:
                csv_rows.append({
                    "t_s": round(tk1, 6),
                    "event_side": f"{seg_name}_end_left" if is_seg_end else seg_name,
                    "d_m": dk1, "u_mps": u_c,
                    "sigma_b_Pa": out.sigma_b, "sigma_th_Pa": out.sigma_th,
                    "sigma_s_raw_Pa": out.sigma_s_raw, "sigma_s_gated_Pa": out.sigma_s_gated,
                    "sigma_tot_Pa": out.sigma_tot,
                    "power_ref_W": -A_ref * out.sigma_tot * u_c,
                })
            if is_seg_end or (k + 1) % max(1, int(round(5.0 / dt_ms))) == 0:
                ts_plot.append(tk1); ds_plot.append(dk1); sigs_plot.append(out.sigma_tot)

        if seg_name == "push":
            sig_push_end = prev_out.sigma_tot
        elif seg_name == "hold":
            sig_hold_end = prev_out.sigma_tot
        elif seg_name == "retract":
            sig_origin_left = prev_out.sigma_tot

    metrics = {
        "sigma_Y_mode": y_mode,
        "dt_ms": dt_ms,
        "sigma_Y_kPa": round(p_h.resolve_sigma_Y(y_mode) / 1e3, 3),
        "push_end_kPa": round(sig_push_end / 1e3, 4),
        "hold_end_kPa": round(sig_hold_end / 1e3, 4),
        "retract_start_right_kPa": round(sig_ret_start / 1e3, 4),
        "origin_left_kPa": round(sig_origin_left / 1e3, 4),
        "peak_pos_kPa": round(peak_pos / 1e3, 4),
        "peak_neg_kPa": round(peak_neg / 1e3, 4),
        "J_neg_stress_kPa_s": round(J_neg_sig_Pa_s / 1e3, 6),
        "J_neg_force_ref_Ns": round(A_ref * J_neg_sig_Pa_s, 6),
        "work_ref_area_J": round(work_J, 6),
    }
    return metrics, (np.array(ts_plot), np.array(ds_plot), np.array(sigs_plot)), csv_rows


def run_exp_H2(out_dir: str, data_dir: str) -> Dict:
    h2_summary = []
    h2_conv = []
    h2_curves = {}

    for ym in ["table", "derived", "none"]:
        for dt_ms in [2.0, 1.0, 0.5]:
            export = (abs(dt_ms - 0.5) < 1e-9)
            m, curve, rows = _run_h2_single(ym, dt_ms=dt_ms, export_rows=export)
            h2_conv.append(m)
            if export:
                h2_summary.append(m)
                h2_curves[ym] = curve
                _write_csv(
                    os.path.join(out_dir, f"h2_timeseries_{ym}.csv"),
                    ["t_s", "event_side", "d_m", "u_mps", "sigma_b_Pa", "sigma_th_Pa",
                     "sigma_s_raw_Pa", "sigma_s_gated_Pa", "sigma_tot_Pa", "power_ref_W"],
                    rows,
                )

    fields_h2 = [
        "sigma_Y_mode", "dt_ms", "sigma_Y_kPa", "push_end_kPa", "hold_end_kPa",
        "retract_start_right_kPa", "origin_left_kPa", "peak_pos_kPa", "peak_neg_kPa",
        "J_neg_stress_kPa_s", "J_neg_force_ref_Ns", "work_ref_area_J",
    ]
    _write_csv(os.path.join(out_dir, "h2_linear_suction_comparison.csv"), fields_h2, h2_summary)
    _write_csv(os.path.join(out_dir, "h2_step_convergence.csv"), fields_h2, h2_conv)

    s3_pct, s3_val = [], []
    with open(os.path.join(data_dir, "plateS3.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s3_pct.append(float(row["process_pct"]))
            s3_val.append(float(row["stress_in_1e-3_MPa_per_mm"]))
    s3_pct, s3_val = np.array(s3_pct), np.array(s3_val)
    s3_stats = {
        "hold_30_50_mean": round(float(np.mean(s3_val[(s3_pct >= 30) & (s3_pct <= 50)])), 4),
        "retract_min": round(float(np.min(s3_val)), 4),
        "retract_min_pct": round(float(s3_pct[np.argmin(s3_val)]), 2),
        "tail_75_95_mean": round(float(np.mean(s3_val[(s3_pct >= 75) & (s3_pct <= 95)])), 4),
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0), dpi=150)
    cols = {"table": "#1f77b4", "derived": "#d62728", "none": "#2ca02c"}
    for ym, (ts, ds, sigs) in h2_curves.items():
        axes[0].plot(ts, sigs / 1e3, color=cols[ym], lw=1.6, label=f"Y={ym}")
        axes[1].plot(ds * 1e3, sigs / 1e3, color=cols[ym], lw=1.6, label=f"Y={ym}")
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_title("H2: Synthetic Linear Stress vs Time (0.5ms)")
    axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("Scalar Stress (kPa)")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_title("H2: Synthetic Stress-Displacement Loop")
    axes[1].set_xlabel("Displacement d (mm)"); axes[1].set_ylabel("Scalar Stress (kPa)")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    axes[2].plot(s3_pct, s3_val, color="#9467bd", lw=1.6, label="plateS3.csv (Digitized E2)")
    axes[2].axhline(0, color="k", lw=0.6)
    axes[2].set_title("Reference Trend: Digitized Fig. S3(b)")
    axes[2].set_xlabel("Process (%)"); axes[2].set_ylabel("Norm. Stress (1e-3 MPa/mm)")
    axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_H2_linear_hysteresis_and_S3b.png"))
    plt.close(fig)

    return {"h2_summary": h2_summary, "h2_convergence": h2_conv, "plateS3_trend_stats": s3_stats}


# ---------------------------------------------------------------------------
# Experiment H3: Mode A vs B (piecewise one-sided work), flat9 check, 3D combined
# ---------------------------------------------------------------------------
def _eval_h3_angle_piecewise(deg: float, mode: str, dt_ms: float = 1.0) -> Dict:
    p_h = TABLE_S2_HORIZONTAL[25]
    foot = FootGeometry()
    assump = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)
    h = dt_ms * 1e-3
    d_max = 0.5 * assump.Lc
    z_const = 0.020
    rad = math.radians(deg)
    a = (math.cos(rad), math.sin(rad))
    ax, ay = a
    wx, wy = ax * abs(ax), ay * abs(ay)

    hm = HorizontalLineModel(p_h, foot, assump, mode=mode, sigma_Y_mode="table")
    hm.initialize_line((0.0, 0.0), a)

    segments = [
        (0.0, 1.0, 0.0, d_max, +d_max, "push"),
        (1.0, 5.0, d_max, d_max, 0.0, "hold"),
        (5.0, 6.0, d_max, 0.0, -d_max, "retract"),
    ]
    work_h = 0.0
    fx_push = fy_push = fx_hold = fy_hold = fx_ret = fy_ret = 0.0

    for t_s, t_e, d_s, d_e, u_c, seg_name in segments:
        n_steps = int(round((t_e - t_s) / h))
        # Exact right-limit power at segment start t_s^+
        if seg_name == "push":
            if mode == "B":
                hm.ch_shared.state.in_contact = True
                sx0 = sy0 = hm.ch_shared.eval_current_stress(0.0, u_c, True).sigma_tot
            else:
                if abs(ax) > 1e-12:
                    hm.ch_x.state.in_contact = True
                    sx0 = hm.ch_x.eval_current_stress(0.0, abs(ax) * u_c, True).sigma_tot
                else:
                    sx0 = 0.0
                if abs(ay) > 1e-12:
                    hm.ch_y.state.in_contact = True
                    sy0 = hm.ch_y.eval_current_stress(0.0, abs(ay) * u_c, True).sigma_tot
                else:
                    sy0 = 0.0
        else:
            if mode == "B":
                sx0 = sy0 = hm.ch_shared.eval_current_stress(d_s, u_c, True).sigma_tot
            else:
                sx0 = hm.ch_x.eval_current_stress(abs(ax) * d_s, abs(ax) * u_c, True).sigma_tot if abs(ax) > 1e-12 else 0.0
                sy0 = hm.ch_y.eval_current_stress(abs(ay) * d_s, abs(ay) * u_c, True).sigma_tot if abs(ay) > 1e-12 else 0.0

        C0 = z_const * (foot.L * sx0 + foot.W * sy0)
        p_prev = (-C0 * wx) * (u_c * ax) + (-C0 * wy) * (u_c * ay)

        res = None
        for k in range(n_steps):
            dk0 = d_s + (d_e - d_s) * (k / n_steps)
            dk1 = d_s + (d_e - d_s) * ((k + 1) / n_steps)
            dkm = 0.5 * (dk0 + dk1)
            res = hm.step(
                (dk0 * ax, dk0 * ay), (u_c * ax, u_c * ay),
                (dk1 * ax, dk1 * ay), (u_c * ax, u_c * ay),
                z1=z_const, h=h,
                p_mid=(dkm * ax, dkm * ay), v_mid=(u_c * ax, u_c * ay),
            )
            if abs(u_c) > 0.0:
                work_h += 0.5 * (p_prev + res.power) * h
            p_prev = res.power

        assert res is not None
        if seg_name == "push":
            fx_push, fy_push = res.Fx, res.Fy
        elif seg_name == "hold":
            fx_hold, fy_hold = res.Fx, res.Fy
        elif seg_name == "retract":
            fx_ret, fy_ret = res.Fx, res.Fy

    return {
        "angle_deg": deg, "mode": mode,
        "Fx_push_N": round(fx_push, 4), "Fy_push_N": round(fy_push, 4),
        "Fmag_push_N": round(math.hypot(fx_push, fy_push), 4),
        "Fx_hold_N": round(fx_hold, 4), "Fy_hold_N": round(fy_hold, 4),
        "Fx_ret_left_N": round(fx_ret, 4), "Fy_ret_left_N": round(fy_ret, 4),
        "work_h_J": round(work_h, 6),
    }


def run_exp_H3(out_dir: str, data_dir: str) -> Dict:
    p_v = TABLE_S1_VERTICAL[25]
    p_h = TABLE_S2_HORIZONTAL[25]
    foot = FootGeometry()
    S = foot.area
    assump = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)

    angles_deg = [0, 15, 30, 45, 60, 90, -30, -45, 135, 180]
    ab_rows = [_eval_h3_angle_piecewise(deg, mode, dt_ms=1.0) for deg in angles_deg for mode in ["A", "B"]]
    _write_csv(
        os.path.join(out_dir, "h3_modeA_vs_modeB_angles.csv"),
        ["angle_deg", "mode", "Fx_push_N", "Fy_push_N", "Fmag_push_N",
         "Fx_hold_N", "Fy_hold_N", "Fx_ret_left_N", "Fy_ret_left_N", "work_h_J"],
        ab_rows,
    )

    # flat9.csv sign-product check (both 2-col model-only and 4-col joint filter)
    t9, ex, ey, mx, my = [], [], [], [], []
    with open(os.path.join(data_dir, "flat9.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            t9.append(float(row["time_s"]))
            ex.append(float(row["exp_Fx_N"])); ey.append(float(row["exp_Fy_N"]))
            mx.append(float(row["model_Fx_N"])); my.append(float(row["model_Fy_N"]))
    t9, ex, ey, mx, my = map(np.array, (t9, ex, ey, mx, my))
    win = (t9 >= 0.50) & (t9 <= 4.10)

    def _rms_dist_bound(fx: np.ndarray, fy: np.ndarray, require_nonneg: bool) -> float:
        prod = fx * fy
        viol = (prod < 0.0) if require_nonneg else (prod > 0.0)
        d = np.where(viol, np.minimum(np.abs(fx), np.abs(fy)), 0.0)
        return float(np.sqrt(np.mean(d ** 2)))

    mask_2col = win & (np.abs(mx) > 0.5) & (np.abs(my) > 0.5)
    mask_4col = mask_2col & (np.abs(ex) > 0.5) & (np.abs(ey) > 0.5)
    flat9_check = {
        "window_s": "0.50-4.10",
        "n_points": int(np.sum(win)),
        "exp_rms_dist_if_FxFy_ge_0_N": round(_rms_dist_bound(ex[win], ey[win], True), 4),
        "exp_rms_dist_if_FxFy_le_0_N": round(_rms_dist_bound(ex[win], ey[win], False), 4),
        "model_rms_dist_if_FxFy_ge_0_N": round(_rms_dist_bound(mx[win], my[win], True), 4),
        "model_rms_dist_if_FxFy_le_0_N": round(_rms_dist_bound(mx[win], my[win], False), 4),
        "model_2col_gt0p5N_neg_pos": [int(np.sum(mx[mask_2col] * my[mask_2col] < 0)),
                                      int(np.sum(mx[mask_2col] * my[mask_2col] > 0))],
        "model_4col_gt0p5N_neg_pos": [int(np.sum(mx[mask_4col] * my[mask_4col] < 0)),
                                      int(np.sum(mx[mask_4col] * my[mask_4col] > 0))],
    }

    # Combined 3D restricted test (smooth half-cosine 45 deg linear horizontal + vertical)
    def _eval_3d(t: float) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        th = math.radians(45.0)
        ax, ay = math.cos(th), math.sin(th)
        if t <= 1.0:
            z, uz = _half_cosine(t, 0.0, 1.0, 0.0, 0.020)
            d, ud = _half_cosine(t, 0.0, 1.0, 0.0, 0.040)
        elif t <= 5.0:
            z, uz, d, ud = 0.020, 0.0, 0.040, 0.0
        elif t <= 6.0:
            z, uz = _half_cosine(t, 5.0, 6.0, 0.020, 0.0)
            d, ud = _half_cosine(t, 5.0, 6.0, 0.040, 0.0)
        else:
            z = uz = d = ud = 0.0
        return (d * ax, d * ay, z), (ud * ax, ud * ay, uz)

    c3d_conv_rows = []
    c3d_curves = {}
    for mode in ["A", "B"]:
        for dt_ms in [5.0, 2.5, 1.25]:
            h3 = dt_ms * 1e-3
            N3 = int(round(6.0 / h3))
            m3d = CombinedMud3DModel(p_v, p_h, foot, assump, horiz_mode=mode)
            ts, fxs, fys, fzs = [0.0], [0.0], [0.0], [0.0]
            ts_rows = [{
                "t_s": 0.0, "event_side": "contact_start", "x_m": 0.0, "y_m": 0.0, "z_m": 0.0,
                "vx_mps": 0.0, "vy_mps": 0.0, "uz_mps": 0.0,
                "Fx_N": 0.0, "Fy_N": 0.0, "Fz_N": 0.0, "power_3d_W": 0.0,
            }]
            work_tot = 0.0
            p_prev = 0.0
            for k in range(N3):
                t0, t1 = k * h3, (k + 1) * h3
                tm = 0.5 * (t0 + t1)
                pos0, vel0 = _eval_3d(t0); pos1, vel1 = _eval_3d(t1); posm, velm = _eval_3d(tm)
                Fx, Fy, Fz, v_left = m3d.step(pos0, vel0, pos1, vel1, h3, pos_mid=posm, vel_mid=velm)
                Fz_use = S * v_left.sigma_tot if v_left is not None else Fz
                pw = Fx * vel1[0] + Fy * vel1[1] - Fz_use * vel1[2]
                work_tot += 0.5 * (p_prev + pw) * h3
                p_prev = pw
                ts.append(t1); fxs.append(Fx); fys.append(Fy); fzs.append(Fz_use)
                if abs(dt_ms - 1.25) < 1e-9:
                    side = "release_left_limit" if v_left is not None else "contact"
                    ts_rows.append({
                        "t_s": round(t1, 6), "event_side": side,
                        "x_m": pos1[0], "y_m": pos1[1], "z_m": pos1[2],
                        "vx_mps": vel1[0], "vy_mps": vel1[1], "uz_mps": vel1[2],
                        "Fx_N": Fx, "Fy_N": Fy, "Fz_N": Fz_use, "power_3d_W": pw,
                    })
                    if v_left is not None:
                        ts_rows.append({
                            "t_s": round(t1, 6), "event_side": "release_right_zero",
                            "x_m": pos1[0], "y_m": pos1[1], "z_m": 0.0,
                            "vx_mps": 0.0, "vy_mps": 0.0, "uz_mps": 0.0,
                            "Fx_N": 0.0, "Fy_N": 0.0, "Fz_N": 0.0, "power_3d_W": 0.0,
                        })

            c3d_conv_rows.append({
                "horiz_mode": mode, "dt_ms": dt_ms,
                "min_Fx_N": round(float(np.min(fxs)), 4), "max_Fx_N": round(float(np.max(fxs)), 4),
                "min_Fy_N": round(float(np.min(fys)), 4), "max_Fy_N": round(float(np.max(fys)), 4),
                "max_Fz_N": round(float(np.max(fzs)), 4), "min_Fz_N": round(float(np.min(fzs)), 4),
                "work_3d_J": round(work_tot, 6),
            })
            if abs(dt_ms - 1.25) < 1e-9:
                c3d_curves[mode] = (np.array(ts), np.array(fxs), np.array(fys), np.array(fzs))
                _write_csv(
                    os.path.join(out_dir, f"h3_combined3d_timeseries_mode{mode}.csv"),
                    ["t_s", "event_side", "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "uz_mps",
                     "Fx_N", "Fy_N", "Fz_N", "power_3d_W"],
                    ts_rows,
                )

    _write_csv(
        os.path.join(out_dir, "h3_combined3d_convergence.csv"),
        ["horiz_mode", "dt_ms", "min_Fx_N", "max_Fx_N", "min_Fy_N", "max_Fy_N",
         "max_Fz_N", "min_Fz_N", "work_3d_J"],
        c3d_conv_rows,
    )

    # 3-cycle repeat energy check on Combined 3D (Mode B, 2.5 ms)
    c3d_rep = []
    h_rep = 2.5e-3
    m_rep = CombinedMud3DModel(p_v, p_h, foot, assump, horiz_mode="B")
    for cyc in range(1, 4):
        for _ in range(int(round(0.2 / h_rep))):
            Fx, Fy, Fz, _ = m_rep.step((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), h_rep)
            assert Fx == 0.0 and Fy == 0.0 and Fz == 0.0
        w_cyc = 0.0; p_prev = 0.0
        for k in range(int(round(6.0 / h_rep))):
            t0, t1 = k * h_rep, (k + 1) * h_rep
            tm = 0.5 * (t0 + t1)
            pos0, vel0 = _eval_3d(t0); pos1, vel1 = _eval_3d(t1); posm, velm = _eval_3d(tm)
            Fx, Fy, Fz, v_left = m_rep.step(pos0, vel0, pos1, vel1, h_rep, pos_mid=posm, vel_mid=velm)
            Fz_use = S * v_left.sigma_tot if v_left is not None else Fz
            pw = Fx * vel1[0] + Fy * vel1[1] - Fz_use * vel1[2]
            w_cyc += 0.5 * (p_prev + pw) * h_rep
            p_prev = pw
        c3d_rep.append({"cycle": cyc, "work_3d_J": round(w_cyc, 6)})
    _write_csv(os.path.join(out_dir, "h3_combined3d_repeat_energy.csv"), ["cycle", "work_3d_J"], c3d_rep)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=150)
    angs_0_90 = [0, 15, 30, 45, 60, 90]
    mag_A = [r["Fmag_push_N"] for r in ab_rows if r["mode"] == "A" and r["angle_deg"] in angs_0_90]
    mag_B = [r["Fmag_push_N"] for r in ab_rows if r["mode"] == "B" and r["angle_deg"] in angs_0_90]
    axes[0].plot(angs_0_90, mag_A, "o-", label="Mode A (Per-Axis)", lw=1.8)
    axes[0].plot(angs_0_90, mag_B, "s--", label="Mode B (Shared Speed)", lw=1.8)
    axes[0].set_title("H3: Push-End |Fh| vs Angle (0-90 deg)")
    axes[0].set_xlabel("Angle (deg)"); axes[0].set_ylabel("Force Magnitude (N)")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    ts, fxs, fys, fzs = c3d_curves["B"]
    axes[1].plot(ts, fxs, label="Fx (Mode B, 45 deg)", lw=1.6)
    axes[1].plot(ts, fys, ls="--", label="Fy (Mode B, 45 deg)", lw=1.6)
    axes[1].plot(ts, fzs, label="Fz (Vertical D4-A)", lw=1.8)
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_title("H3: Combined 3D Restricted Trajectory (dt=1.25ms)")
    axes[1].set_xlabel("Time (s)"); axes[1].set_ylabel("Force (N)")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_H3_modeAB_and_combined3D.png"))
    plt.close(fig)

    return {
        "ab_angles": ab_rows,
        "flat9_sign_check": flat9_check,
        "combined3d_conv": c3d_conv_rows,
        "combined3d_repeat": c3d_rep,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run E1 CPU mud model experiments (V, H1, H2, H3).")
    parser.add_argument("--output-dir", default=DEFAULT_OUT_DIR, help="Directory for CSVs, plots, and summary JSON.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Directory containing plate8.csv, flat9.csv, plateS3.csv.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    res_V = run_exp_V(args.output_dir)
    res_H1 = run_exp_H1(args.output_dir, args.data_dir)
    res_H2 = run_exp_H2(args.output_dir, args.data_dir)
    res_H3 = run_exp_H3(args.output_dir, args.data_dir)

    summary = {
        "config": {
            "output_dir": args.output_dir,
            "data_dir": args.data_dir,
            "foot_m": {"L": 0.080, "W": 0.065, "h_F": 0.026, "area_m2": 0.0052},
            "assumptions": {"Lc_m": 0.080, "Tr_s": 1.0, "nu_inv_s": 0.02},
        },
        "V": res_V,
        "H1": res_H1,
        "H2": res_H2,
        "H3": res_H3,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[OK] All E1 CPU experiments completed. Outputs saved to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
