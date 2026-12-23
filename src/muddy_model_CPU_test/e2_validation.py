"""Digitize Fig. S12(b) (Experiment black, Proposed model green, Linear red) from 400 dpi render
and run E2 vertical reproducibility check using VerticalD4AModel.

Saves all outputs to --output-dir (default: runs/muddy_model_CPU_results/E1_E5/E2_validation).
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
from PIL import Image

# Ensure muddy_model_CPU_test is importable
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from core import VerticalD4AModel
from params import FootGeometry, TABLE_S1_VERTICAL, UnresolvedAssumptions


DEFAULT_OUT_DIR = "/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E2_validation"
DEFAULT_IMG_PATH = "/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E2_validation/inputs/figS12_bc_400dpi.png"


def _find_panel_b_box(rgb: np.ndarray) -> Tuple[int, int, int, int]:
    """Detect axes box (x0, x1, y0_top, y1_bot) of panel (b) in figS12_bc_400dpi.png."""
    h, w, _ = rgb.shape
    # Panel (b) is in left half: x in [0.05*w, 0.50*w]
    gray = rgb.mean(axis=2)
    dark = gray < 120
    # Horizontal lines (top/bottom axes spines) in left half
    sub_h = dark[:, int(0.10 * w):int(0.48 * w)]
    row_counts = sub_h.sum(axis=1)
    h_rows = np.where(row_counts > int(0.30 * w))[0]
    y0_top = int(h_rows[0])
    y1_bot = int(h_rows[-1])
    # Vertical lines (left/right axes spines) between y0_top and y1_bot
    sub_v = dark[y0_top:y1_bot + 1, :int(0.52 * w)]
    col_counts = sub_v.sum(axis=0)
    v_cols = np.where(col_counts > int(0.75 * (y1_bot - y0_top)))[0]
    # Pick left-most spine > 0.06*w and right-most spine
    v_cols = v_cols[v_cols > int(0.06 * w)]
    x0 = int(v_cols[0])
    x1 = int(v_cols[-1])
    return x0, x1, y0_top, y1_bot


def digitize_figS12b(img_path: str) -> Tuple[Dict, List[Dict]]:
    """Extract Experiment (black), Proposed model (green), and Linear (dark red) curves from Fig. S12(b)."""
    rgb = np.array(Image.open(img_path).convert("RGB"))
    x0, x1, y0, y1 = _find_panel_b_box(rgb)
    # Axes ranges in Fig. S12(b):
    # Note: inspect ticks: x goes 0 to ~9.5 s (ticks at 0, 2, 4, 6, 8); y goes -0.015 to 0.020 MPa
    # Detect tick x-positions at bottom spine (y1 - 12 .. y1 - 2) for exact x calibration!
    gray = rgb.mean(axis=2)
    tick_band = gray[y1 - 10:y1 - 2, x0 + 5:x1 - 5] < 120
    tick_cols = np.where(tick_band.mean(axis=0) > 0.5)[0] + (x0 + 5)
    # Cluster tick columns
    ticks_x = []
    if len(tick_cols) > 0:
        cur = [int(tick_cols[0])]
        for c in tick_cols[1:]:
            if c - cur[-1] <= 4:
                cur.append(int(c))
            else:
                ticks_x.append(float(np.mean(cur)))
                cur = [int(c)]
        ticks_x.append(float(np.mean(cur)))
    # In Fig. S12(b), major x ticks inside (x0, x1) are at t = 2, 4, 6, 8 s (x0 is t=0)
    if len(ticks_x) >= 4:
        # Linear fit: t = (x - x0) / px_per_sec using ticks at 2, 4, 6, 8
        t_known = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
        x_known = np.array([float(x0)] + ticks_x[:4])
        px_per_sec = float(np.polyfit(t_known, x_known, 1)[0])
        t_max = (x1 - x0) / px_per_sec
    else:
        t_max = 9.5
        px_per_sec = (x1 - x0) / t_max

    y_min_MPa, y_max_MPa = -0.015, 0.020
    px_per_MPa = (y1 - y0) / (y_max_MPa - y_min_MPa)

    # Mask out legend box in bottom-left of panel (b): t in [0.5, 4.5], y in [-0.013, -0.001]
    def in_legend(x_px: int, y_px: int) -> bool:
        t_val = (x_px - x0) / px_per_sec
        s_val = y_max_MPa - (y_px - y0) / px_per_MPa
        return (0.45 <= t_val <= 4.55) and (-0.0135 <= s_val <= -0.0012)

    # Extract per-column median y for green (Proposed model), red (Linear), black (Experiment)
    rows = []
    widths_exp, widths_mod = [], []
    # Sample at 0.02 s grid from 0.0 to min(9.4, t_max)
    t_grid = np.arange(0.0, min(9.40, t_max - 0.02), 0.02)

    for t in t_grid:
        cx = int(round(x0 + t * px_per_sec))
        if cx <= x0 + 2 or cx >= x1 - 2:
            continue
        col_rgb = rgb[y0 + 3:y1 - 3, cx, :].astype(float)
        R, G, B = col_rgb[:, 0], col_rgb[:, 1], col_rgb[:, 2]
        ys = np.arange(y0 + 3, y1 - 3)
        valid_mask = np.array([not in_legend(cx, int(yy)) for yy in ys])

        # Green curve (Proposed model): G significantly higher than R and B
        m_green = valid_mask & (G > 110) & (G - R > 45) & (G - B > 20)
        # Dark red dotted curve (Linear): R > 100 and R - G > 55 and R - B > 55
        m_red = valid_mask & (R > 100) & (R - G > 55) & (R - B > 55)
        # Black dashed-dot curve (Experiment): all channels dark (< 65)
        m_black = valid_mask & (R < 65) & (G < 65) & (B < 65)

        def to_MPa(mask, width_list=None):
            idx = np.where(mask)[0]
            if len(idx) == 0:
                return None
            if width_list is not None:
                width_list.append(int(idx[-1] - idx[0] + 1))
            y_med = float(np.median(ys[idx]))
            return y_max_MPa - (y_med - y0) / px_per_MPa

        s_exp = to_MPa(m_black, widths_exp)
        s_mod = to_MPa(m_green, widths_mod)
        s_lin = to_MPa(m_red)
        rows.append({
            "t_s": round(float(t), 4),
            "exp_MPa": round(s_exp, 6) if s_exp is not None else "",
            "paper_model_MPa": round(s_mod, 6) if s_mod is not None else "",
            "linear_MPa": round(s_lin, 6) if s_lin is not None else "",
        })

    # Interpolate small gaps in digitized dashed black line for continuous comparison
    meta = {
        "box_px": {"x0": x0, "x1": x1, "y0": y0, "y1": y1},
        "ticks_x_px": [round(v, 2) for v in ticks_x[:5]],
        "px_per_sec": round(px_per_sec, 3),
        "px_per_MPa": round(px_per_MPa, 2),
        "t_max_s": round(t_max, 3),
        "exp_linewidth_px_median": float(np.median(widths_exp)) if widths_exp else 0.0,
        "exp_linewidth_uncertainty_kPa": round(
            0.5 * (float(np.median(widths_exp)) if widths_exp else 0.0) / px_per_MPa * 1e3, 3
        ),
        "model_linewidth_px_median": float(np.median(widths_mod)) if widths_mod else 0.0,
    }
    return meta, rows


def _interp_series(rows: List[Dict], key: str) -> Tuple[np.ndarray, np.ndarray]:
    ts = np.array([r["t_s"] for r in rows], dtype=float)
    valid_t, valid_v = [], []
    for r in rows:
        if r[key] != "":
            valid_t.append(float(r["t_s"]))
            valid_v.append(float(r[key]))
    vals = np.interp(ts, valid_t, valid_v)
    return ts, vals


def run_e2(img_path: str, out_dir: str) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    meta, dig_rows = digitize_figS12b(img_path)

    # Save digitized CSV
    dig_csv = os.path.join(out_dir, "figS12b_digitized.csv")
    with open(dig_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["t_s", "exp_MPa", "paper_model_MPa", "linear_MPa"])
        w.writeheader()
        w.writerows(dig_rows)

    ts_dig, exp_MPa = _interp_series(dig_rows, "exp_MPa")
    _, mod_MPa = _interp_series(dig_rows, "paper_model_MPa")
    _, lin_MPa = _interp_series(dig_rows, "linear_MPa")

    # Infer piecewise-linear timing from Linear curve (proportional to depth z(t)):
    # Push: 0 -> t_push_end; Hold: t_push_end -> t_ret_start; Retract: t_ret_start -> t_geo_release
    lin_peak = float(np.max(lin_MPa))
    t_push_end = float(ts_dig[np.argmax(lin_MPa >= 0.96 * lin_peak)])
    # Find last time Linear >= 0.96 * peak
    hold_idx = np.where(lin_MPa >= 0.96 * lin_peak)[0]
    t_ret_start = float(ts_dig[hold_idx[-1]])
    # Find first time after t_ret_start where Linear <= 0.02 * peak
    after_ret = np.where((ts_dig > t_ret_start) & (lin_MPa <= 0.02 * lin_peak))[0]
    t_geo_release = float(ts_dig[after_ret[0]]) if len(after_ret) > 0 else 8.00

    # From Fig. S12(c), max intrusion depth z_max = 14.0 mm (0.014 m)
    z_max = 0.014
    u_push = z_max / t_push_end
    u_ret = -z_max / (t_geo_release - t_ret_start)

    def eval_s12_traj(t: float) -> Tuple[float, float]:
        if t <= 0.0:
            return 0.0, 0.0
        if t <= t_push_end:
            return u_push * t, u_push
        if t <= t_ret_start:
            return z_max, 0.0
        if t <= t_geo_release:
            return max(0.0, z_max + u_ret * (t - t_ret_start)), u_ret
        return 0.0, 0.0

    # Run our VerticalD4AModel with ZERO tuning (Table S1 W=25%, default Assumed Lc=0.08, Tr=1.0, nu=0.02)
    # Compare both sigma_Y = table (7.1 kPa) and derived (7.42 kPa)
    foot = FootGeometry()
    assump = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)
    p25 = TABLE_S1_VERTICAL[25]
    h = 2.0e-3  # 2 ms

    sim_results = {}
    metrics_rows = []
    for y_mode in ["table", "derived"]:
        m = VerticalD4AModel(p25, foot, assump, sigma_Y_mode=y_mode)
        t_end = float(ts_dig[-1])
        N = int(round(t_end / h))
        t_sim = [0.0]
        sig_sim_MPa = [0.0]
        for k in range(N):
            t0, t1 = k * h, (k + 1) * h
            tm = 0.5 * (t0 + t1)
            z0, u0 = eval_s12_traj(t0); z1, u1 = eval_s12_traj(t1); zm, um = eval_s12_traj(tm)
            Fz, out, left_out = m.step(z0, u0, z1, u1, h, z_mid=zm, u_mid=um)
            t_sim.append(t1)
            sig_sim_MPa.append(out.sigma_tot / 1e6)

        t_sim = np.array(t_sim)
        sig_sim_MPa = np.array(sig_sim_MPa)
        sim_on_dig = np.interp(ts_dig, t_sim, sig_sim_MPa)
        sim_results[y_mode] = sim_on_dig

        # Compute E2 metrics on stress (kPa) and equivalent flat-foot force (N = stress_Pa * 0.0052)
        hold_win = (ts_dig >= t_ret_start - 2.0) & (ts_dig <= t_ret_start - 0.1)
        ret_win = (ts_dig >= t_ret_start) & (ts_dig <= t_end)
        contact_win = (ts_dig >= 0.0) & (ts_dig <= t_geo_release)
        dt_g = float(ts_dig[1] - ts_dig[0])

        # Release time: last time stress < -0.001 MPa (-1 kPa noise band) and stays within band
        noise_band_MPa = 0.001
        below_exp = np.where((ts_dig >= t_ret_start) & (exp_MPa < -noise_band_MPa))[0]
        t_rel_exp = float(ts_dig[below_exp[-1]]) if len(below_exp) > 0 else float("nan")
        below_sim = np.where((ts_dig >= t_ret_start) & (sim_on_dig < -noise_band_MPa))[0]
        t_rel_sim = float(ts_dig[below_sim[-1]]) if len(below_sim) > 0 else float("nan")

        J_neg_exp_kPa_s = float(np.trapz(np.maximum(0.0, -exp_MPa[ret_win]) * 1e3, ts_dig[ret_win]))
        J_neg_sim_kPa_s = float(np.trapz(np.maximum(0.0, -sim_on_dig[ret_win]) * 1e3, ts_dig[ret_win]))
        J_neg_mod_kPa_s = float(np.trapz(np.maximum(0.0, -mod_MPa[ret_win]) * 1e3, ts_dig[ret_win]))

        rmse_full_vs_exp = float(np.sqrt(np.mean((sim_on_dig - exp_MPa) ** 2)) * 1e3)
        rmse_contact_vs_exp = float(np.sqrt(np.mean((sim_on_dig[contact_win] - exp_MPa[contact_win]) ** 2)) * 1e3)
        rmse_full_vs_mod = float(np.sqrt(np.mean((sim_on_dig - mod_MPa) ** 2)) * 1e3)
        rmse_mod_vs_exp = float(np.sqrt(np.mean((mod_MPa - exp_MPa) ** 2)) * 1e3)

        metrics_rows.append({
            "sigma_Y_mode": y_mode,
            "hold_mean_exp_kPa": round(float(np.mean(exp_MPa[hold_win]) * 1e3), 3),
            "hold_mean_sim_kPa": round(float(np.mean(sim_on_dig[hold_win]) * 1e3), 3),
            "hold_mean_paper_model_kPa": round(float(np.mean(mod_MPa[hold_win]) * 1e3), 3),
            "retract_peak_exp_kPa": round(float(np.min(exp_MPa[ret_win]) * 1e3), 3),
            "retract_peak_sim_kPa": round(float(np.min(sim_on_dig[ret_win]) * 1e3), 3),
            "retract_peak_paper_model_kPa": round(float(np.min(mod_MPa[ret_win]) * 1e3), 3),
            "J_neg_exp_kPa_s": round(J_neg_exp_kPa_s, 3),
            "J_neg_sim_kPa_s": round(J_neg_sim_kPa_s, 3),
            "J_neg_paper_model_kPa_s": round(J_neg_mod_kPa_s, 3),
            "t_release_exp_s": round(t_rel_exp, 3),
            "t_release_sim_s": round(t_rel_sim, 3),
            "t_geo_release_s": round(t_geo_release, 3),
            "rmse_full_sim_vs_exp_kPa": round(rmse_full_vs_exp, 3),
            "rmse_contact_sim_vs_exp_kPa": round(rmse_contact_vs_exp, 3),
            "rmse_full_sim_vs_paper_model_kPa": round(rmse_full_vs_mod, 3),
            "rmse_full_paper_model_vs_exp_kPa": round(rmse_mod_vs_exp, 3),
        })

    # Save metrics and residuals CSV
    with open(os.path.join(out_dir, "e2_figS12b_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics_rows[0].keys()))
        w.writeheader()
        w.writerows(metrics_rows)

    res_rows = []
    for i in range(len(ts_dig)):
        res_rows.append({
            "t_s": round(float(ts_dig[i]), 4),
            "exp_kPa": round(float(exp_MPa[i] * 1e3), 4),
            "paper_model_kPa": round(float(mod_MPa[i] * 1e3), 4),
            "sim_table_kPa": round(float(sim_results["table"][i] * 1e3), 4),
            "sim_derived_kPa": round(float(sim_results["derived"][i] * 1e3), 4),
            "res_table_minus_exp_kPa": round(float((sim_results["table"][i] - exp_MPa[i]) * 1e3), 4),
        })
    with open(os.path.join(out_dir, "e2_figS12b_residuals.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res_rows[0].keys()))
        w.writeheader()
        w.writerows(res_rows)

    # Overlay and residual plot
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.8), dpi=150, sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1.0]})
    axes[0].plot(ts_dig, exp_MPa * 1e3, "k--", lw=1.8, label="Chen 2026 Fig.S12(b) Experiment (digitized)")
    axes[0].plot(ts_dig, mod_MPa * 1e3, color="#2ca02c", lw=1.6, alpha=0.85, label="Chen 2026 Proposed model (digitized)")
    axes[0].plot(ts_dig, sim_results["table"] * 1e3, color="#1f77b4", lw=1.8, label="Our D4-A (Table S1 W=25%, Y=table, Lc=0.08m)")
    axes[0].plot(ts_dig, sim_results["derived"] * 1e3, color="#d62728", ls=":", lw=1.5, label="Our D4-A (Y=derived)")
    axes[0].axvline(t_geo_release, color="gray", ls="--", lw=1.0, label=f"Geo release t={t_geo_release:.2f}s (z=0)")
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_ylabel("Vertical Stress (kPa)")
    axes[0].set_title("E2 Reproducibility Check: Fig. S12(b) 1D Vertical Intrusion-Hold-Retract (W=25%)")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[0].grid(alpha=0.3)

    axes[1].plot(ts_dig, (sim_results["table"] - exp_MPa) * 1e3, color="#1f77b4", lw=1.3, label="Sim(table) - Exp")
    axes[1].plot(ts_dig, (mod_MPa - exp_MPa) * 1e3, color="#2ca02c", ls="--", lw=1.1, label="Paper model - Exp")
    axes[1].axvline(t_geo_release, color="gray", ls="--", lw=1.0)
    axes[1].axhline(0, color="k", lw=0.7)
    axes[1].set_xlabel("Time (s)"); axes[1].set_ylabel("Residual (kPa)")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig_E2_S12b_overlay_and_residual.png"))
    plt.close(fig)

    summary = {
        "digitization_meta": meta,
        "inferred_protocol_from_linear_and_S12c": {
            "z_max_m": z_max,
            "t_push_end_s": round(t_push_end, 3),
            "t_ret_start_s": round(t_ret_start, 3),
            "t_geo_release_s": round(t_geo_release, 3),
            "u_push_mps": round(u_push, 5),
            "u_ret_mps": round(u_ret, 5),
        },
        "assumptions_zero_tuning": {"Lc_m": assump.Lc, "Tr_s": assump.Tr, "nu_inv_s": assump.nu},
        "metrics": metrics_rows,
    }
    with open(os.path.join(out_dir, "e2_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("[OK] E2 completed:", json.dumps(summary["metrics"][0], ensure_ascii=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run E2 Fig. S12(b) vertical reproducibility check.")
    parser.add_argument("--img", default=DEFAULT_IMG_PATH, help="Path to 400 dpi Fig. S12(b)-(c) PNG.")
    parser.add_argument("--output-dir", default=DEFAULT_OUT_DIR, help="Output directory for E2 CSVs and plots.")
    args = parser.parse_args()
    run_e2(args.img, args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
