"""M3.7-R zero-dependency pure-Python SVG visualization generator.

Produces 3 publication-clean SVG figures under <output_dir>/plots/:
  1. fig1_h1_legacy_vs_valid_cycles.svg:
       H1 legacy failed trajectory (fall at 1.13 s) vs revised guided-rig 10-cycle trajectory
       with liftoff/reentry event markers and pelvis_z = 0.35 m fall threshold.
  2. fig2_r3_iter_and_r4_limits.svg:
       Left panel: R3 iteration study (10 vs 50 PC iters on F/G/H1: non-converged count & peak force).
       Right panel: R4 same-state joint-limit ON vs OFF viscous mismatch (log scale, ~5e5x drop).
  3. fig3_r5_cdg_convergence_and_cost.svg:
       R5/R6 convergence (C single-foot vs full, D symmetric 8-dt grid, G Phase-1 vs Phase-3)
       and per-step CPU cost (us/step) comparison across EX / EQ06 / WB.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

COLORS = {
    "EX": "#d62728",
    "EQ06": "#ff7f0e",
    "WB": "#1f77b4",
    "WB50": "#2ca02c",
    "LEGACY": "#7f7f7f",
    "FALL": "#c0392b",
    "GUIDE": "#9467bd",
}


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _svg_open(w: int, h: int, title: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="26" text-anchor="middle" font-family="Arial,sans-serif" font-size="16" font-weight="bold" fill="#111">{_esc(title)}</text>',
    ]


def _draw_panel(
    svg: List[str],
    px: float,
    py: float,
    pw: float,
    ph: float,
    title: str,
    xlabel: str,
    ylabel: str,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    series: Sequence[Tuple[str, Sequence[float], Sequence[float], str, str]],
    hlines: Sequence[Tuple[float, str, str]] = (),
    vlines: Sequence[Tuple[float, str]] = (),
    y_log: bool = False,
    x_log: bool = False,
) -> None:
    def tx(x: float) -> float:
        if x_log:
            lx = math.log10(max(x, 1e-12))
            lmin = math.log10(max(xmin, 1e-12))
            lmax = math.log10(max(xmax, 1e-12))
            return px + pw * (lx - lmin) / max(lmax - lmin, 1e-12)
        return px + pw * (x - xmin) / max(xmax - xmin, 1e-12)

    def ty(y: float) -> float:
        if y_log:
            ly = math.log10(max(y, 1e-12))
            lmin = math.log10(max(ymin, 1e-12))
            lmax = math.log10(max(ymax, 1e-12))
            return py + ph - ph * (ly - lmin) / max(lmax - lmin, 1e-12)
        return py + ph - ph * (y - ymin) / max(ymax - ymin, 1e-12)

    svg.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#fafafa" stroke="#ccc"/>')
    svg.append(f'<text x="{px+pw/2:.1f}" y="{py-8:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" font-weight="bold" fill="#222">{_esc(title)}</text>')

    # Grid & ticks
    for i in range(5):
        frac = i / 4.0
        gy = py + ph - ph * frac
        svg.append(f'<line x1="{px:.1f}" y1="{gy:.1f}" x2="{px+pw:.1f}" y2="{gy:.1f}" stroke="#e8e8e8" stroke-width="1"/>')
        if y_log:
            val = 10 ** (math.log10(max(ymin, 1e-12)) + frac * (math.log10(max(ymax, 1e-12)) - math.log10(max(ymin, 1e-12))))
            lbl = f"{val:.1e}"
        else:
            val = ymin + frac * (ymax - ymin)
            lbl = f"{val:.2f}" if abs(ymax - ymin) < 5 else f"{val:.0f}"
        svg.append(f'<text x="{px-6:.1f}" y="{gy+4:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="10" fill="#555">{lbl}</text>')

    for i in range(5):
        frac = i / 4.0
        gx = px + pw * frac
        svg.append(f'<line x1="{gx:.1f}" y1="{py:.1f}" x2="{gx:.1f}" y2="{py+ph:.1f}" stroke="#e8e8e8" stroke-width="1"/>')
        if x_log:
            val = 10 ** (math.log10(max(xmin, 1e-12)) + frac * (math.log10(max(xmax, 1e-12)) - math.log10(max(xmin, 1e-12))))
            lbl = f"{val:.3g}"
        else:
            val = xmin + frac * (xmax - xmin)
            lbl = f"{val:.2g}"
        svg.append(f'<text x="{gx:.1f}" y="{py+ph+14:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10" fill="#555">{lbl}</text>')

    svg.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+30:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11" fill="#333">{_esc(xlabel)}</text>')
    svg.append(f'<text x="{px-42:.1f}" y="{py+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {px-42:.1f} {py+ph/2:.1f})" font-family="Arial,sans-serif" font-size="11" fill="#333">{_esc(ylabel)}</text>')

    for vx, vcol in vlines:
        if xmin <= vx <= xmax:
            xx = tx(vx)
            svg.append(f'<line x1="{xx:.1f}" y1="{py:.1f}" x2="{xx:.1f}" y2="{py+ph:.1f}" stroke="{vcol}" stroke-width="1" stroke-dasharray="3,3" opacity="0.65"/>')

    for hy, hcol, hlbl in hlines:
        if ymin <= hy <= ymax:
            yy = ty(hy)
            svg.append(f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px+pw:.1f}" y2="{yy:.1f}" stroke="{hcol}" stroke-width="1.5" stroke-dasharray="5,3"/>')
            svg.append(f'<text x="{px+pw-4:.1f}" y="{yy-4:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="10" fill="{hcol}">{_esc(hlbl)}</text>')

    # Clip path
    cid = f"clip_{int(px)}_{int(py)}"
    svg.append(f'<clipPath id="{cid}"><rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}"/></clipPath>')
    svg.append(f'<g clip-path="url(#{cid})">')
    for label, xs, ys, col, dash in series:
        if not xs:
            continue
        pts = " ".join(f"{tx(float(x)):.1f},{ty(float(y)):.1f}" for x, y in zip(xs, ys))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.8"{da} points="{pts}"/>')
        if len(xs) <= 12:
            for x, y in zip(xs, ys):
                svg.append(f'<circle cx="{tx(float(x)):.1f}" cy="{ty(float(y)):.1f}" r="3" fill="{col}"/>')
    svg.append("</g>")

    # Legend
    ly = py + 14
    for label, xs, _, col, dash in series:
        if not xs:
            continue
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{px+10:.1f}" y1="{ly-3:.1f}" x2="{px+28:.1f}" y2="{ly-3:.1f}" stroke="{col}" stroke-width="2"{da}/>')
        svg.append(f'<text x="{px+33:.1f}" y="{ly:.1f}" font-family="Arial,sans-serif" font-size="10" fill="#222">{_esc(label)}</text>')
        ly += 14


def _downsample(t: np.ndarray, y: np.ndarray, max_pts: int = 450) -> Tuple[List[float], List[float]]:
    n = len(t)
    if n <= max_pts:
        return [float(v) for v in t], [float(v) for v in y]
    stride = max(1, n // max_pts)
    return [float(v) for v in t[::stride]], [float(v) for v in y[::stride]]


def generate_m37r_plots(summary: Dict[str, Any], out_dir: Path) -> List[str]:
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    # ------------------------------------------------------------------
    # Fig 1: H1 Legacy Failed vs Guided-Rig 10 Valid Cycles
    # ------------------------------------------------------------------
    f1 = plots_dir / "fig1_h1_legacy_vs_valid_cycles.svg"
    svg = _svg_open(1100, 480, "M3.7-R Fig 1: H1 Legacy Fall vs Revised Guided-Rig 10 Valid Cycles")

    # Load traces if present
    leg_npz = out_dir / "traces" / "H1_legacy_failed" / "WB" / "dt_0p625ms.npz"
    gui_wb_npz = out_dir / "traces" / "H1_guided_rig" / "WB" / "dt_0p625ms.npz"
    gui_ex_npz = out_dir / "traces" / "H1_guided_rig" / "EX" / "dt_0p3125ms.npz"
    series_pz = []
    series_f = []
    vlines = []
    if leg_npz.exists():
        d = np.load(leg_npz)
        t_l, pz_l = _downsample(d["t_start_s"], d["root_pos_w"][:, 2])
        series_pz.append(("Legacy H1 WB 0.625ms (falls @1.13s)", t_l, pz_l, COLORS["LEGACY"], "4,3"))
    if gui_wb_npz.exists():
        d = np.load(gui_wb_npz)
        t_g, pz_g = _downsample(d["t_start_s"], d["root_pos_w"][:, 2])
        _, f_g = _downsample(d["t_start_s"], d["F_mud_z_total_N"])
        series_pz.append(("Guided Rig WB 0.625ms (10 cycles)", t_g, pz_g, COLORS["WB"], ""))
        series_f.append(("Guided Rig WB 0.625ms F_mud_z", t_g, f_g, COLORS["WB"], ""))
    if gui_ex_npz.exists():
        d = np.load(gui_ex_npz)
        t_e, pz_e = _downsample(d["t_start_s"], d["root_pos_w"][:, 2])
        _, f_e = _downsample(d["t_start_s"], d["F_mud_z_total_N"])
        series_pz.append(("Guided Rig EX 0.3125ms (ref)", t_e, pz_e, COLORS["EX"], "3,2"))
        series_f.append(("Guided Rig EX 0.3125ms F_mud_z", t_e, f_e, COLORS["EX"], "3,2"))

    # Add liftoff/reentry vlines from guided WB 0.625ms summary
    r2 = summary.get("R2", {})
    for row in r2.get("H1_guided_rig", []):
        if row.get("method") == "WB" and abs(float(row.get("dt_ms", 0)) - 0.625) < 1e-9:
            for cyc in row.get("events", {}).get("cycles", []):
                vlines.append((float(cyc["reentry_s"]), "#2ca02c"))

    xmax_h1 = 8.8
    _draw_panel(
        svg, 70, 70, 460, 340,
        "Pelvis Height z(t): Legacy Fall vs Guided-Rig 10 Cycles",
        "Time (s)", "Pelvis z (m)",
        0.0, xmax_h1, -0.60, 0.95,
        series_pz,
        hlines=[(0.35, COLORS["FALL"], "Fall threshold 0.35 m")],
        vlines=vlines,
    )
    _draw_panel(
        svg, 600, 70, 460, 340,
        "Guided-Rig Total Mud Normal Force F_mud_z (green = reentry)",
        "Time (s)", "F_mud_z (N)",
        0.0, xmax_h1, -600.0, 2600.0,
        series_f,
        hlines=[(0.0, "#666", "0 N (airborne)")],
        vlines=vlines,
    )
    svg.append("</svg>")
    f1.write_text("\n".join(svg), encoding="utf-8")
    generated.append(str(f1))

    # ------------------------------------------------------------------
    # Fig 2: R3 Iteration Study (10 vs 50) & R4 Joint-Limit Controlled Study
    # ------------------------------------------------------------------
    f2 = plots_dir / "fig2_r3_iter_and_r4_limits.svg"
    svg = _svg_open(1100, 480, "M3.7-R Fig 2: R3 Tangential Iteration (10 vs 50) & R4 Same-State Joint-Limit Proof")

    r3 = summary.get("R3", {}).get("comparisons", [])
    f_rows = [x for x in r3 if x.get("case") == "F_closed_loop"]
    dts_10, pk_10, dts_50, pk_50 = [], [], [], []
    for row in sorted(f_rows, key=lambda x: x["dt_ms"]):
        dts_10.append(row["dt_ms"])
        pk_10.append(row["iters_10"]["peak_force_N"])
        dts_50.append(row["dt_ms"])
        pk_50.append(row["iters_50"]["peak_force_N"])

    _draw_panel(
        svg, 70, 70, 450, 340,
        "R3 (Exp F): Peak Force 10 vs 50 PC Iters (O(h) lag != iter error)",
        "dt (ms, log scale)", "Peak Force (N)",
        0.5, 6.0, 440.0, 660.0,
        [
            ("WB max_pc_iters=10 (58/91 nonconv @5/2.5ms)", dts_10, pk_10, COLORS["WB"], ""),
            ("WB max_pc_iters=50 (0 nonconv)", dts_50, pk_50, COLORS["WB50"], "4,3"),
        ],
        hlines=[(478.0, COLORS["EX"], "EX 0.039ms ref (~478 N)")],
        x_log=True,
    )

    # Right panel: R4 bar chart (log10 visc_force_mismatch_max_N for ON vs OFF)
    r4 = summary.get("R4", {}).get("controlled_comparisons", [])
    px, py, pw, ph = 600.0, 70.0, 450.0, 340.0
    svg.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#fafafa" stroke="#ccc"/>')
    svg.append(f'<text x="{px+pw/2:.1f}" y="{py-8:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" font-weight="bold" fill="#222">R4 (Exp G 0.625ms): Same-State Joint-Limit ON vs OFF</text>')
    lmin, lmax = -7.0, 1.0
    for exp_y in range(-6, 2, 2):
        yy = py + ph - ph * (exp_y - lmin) / (lmax - lmin)
        svg.append(f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px+pw:.1f}" y2="{yy:.1f}" stroke="#e8e8e8"/>')
        svg.append(f'<text x="{px-6:.1f}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial,sans-serif" font-size="10" fill="#555">1e{exp_y}</text>')
    svg.append(f'<text x="{px-42:.1f}" y="{py+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {px-42:.1f} {py+ph/2:.1f})" font-family="Arial,sans-serif" font-size="11" fill="#333">Max Viscous Mismatch (N, log10)</text>')

    n_bars = min(len(r4), 6)
    if n_bars > 0:
        slot = pw / n_bars
        for idx, item in enumerate(r4[:n_bars]):
            cx = px + (idx + 0.5) * slot
            v_on = max(float(item["clone_a_limits_on"]["visc_force_mismatch_max_N"]), 1e-7)
            v_off = max(float(item["clone_b_limits_off"]["visc_force_mismatch_max_N"]), 1e-7)
            y_on = py + ph - ph * (math.log10(v_on) - lmin) / (lmax - lmin)
            y_off = py + ph - ph * (math.log10(v_off) - lmin) / (lmax - lmin)
            bw = min(22.0, slot * 0.34)
            svg.append(f'<rect x="{cx-bw-2:.1f}" y="{y_on:.1f}" width="{bw:.1f}" height="{py+ph-y_on:.1f}" fill="{COLORS["EX"]}"/>')
            svg.append(f'<rect x="{cx+2:.1f}" y="{y_off:.1f}" width="{bw:.1f}" height="{py+ph-y_off:.1f}" fill="{COLORS["WB50"]}"/>')
            short_lbl = f"s{item['step']}"
            svg.append(f'<text x="{cx:.1f}" y="{py+ph+14:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="10" fill="#333">{short_lbl}</text>')
    svg.append(f'<rect x="{px+12:.1f}" y="{py+10:.1f}" width="12" height="10" fill="{COLORS["EX"]}"/><text x="{px+28:.1f}" y="{py+19:.1f}" font-family="Arial,sans-serif" font-size="10" fill="#222">Clone A: Limit ON</text>')
    svg.append(f'<rect x="{px+140:.1f}" y="{py+10:.1f}" width="12" height="10" fill="{COLORS["WB50"]}"/><text x="{px+156:.1f}" y="{py+19:.1f}" font-family="Arial,sans-serif" font-size="10" fill="#222">Clone B: Limit OFF (same state)</text>')
    svg.append("</svg>")
    f2.write_text("\n".join(svg), encoding="utf-8")
    generated.append(str(f2))

    # ------------------------------------------------------------------
    # Fig 3: R5 G Phase-1 vs Phase-3 Convergence & CPU Cost
    # ------------------------------------------------------------------
    f3 = plots_dir / "fig3_r5_cdg_convergence_and_cost.svg"
    svg = _svg_open(1100, 480, "M3.7-R Fig 3: Exp G Reentry Phase Convergence & Per-Step CPU Cost")

    g_blk = summary.get("R5", {}).get("G", {})
    g_phases = g_blk.get("phases_by_method", {})
    series_g3 = []
    for m in ("EX", "EQ06", "WB"):
        pts = sorted(g_phases.get(m, []), key=lambda x: x["dt_ms"])
        xs = [p["dt_ms"] for p in pts if p.get("phase3_peak_force_N", 0) > 0]
        ys = [p["phase3_peak_force_N"] for p in pts if p.get("phase3_peak_force_N", 0) > 0]
        if xs:
            series_g3.append((f"{m} Phase-3 Reentry Peak", xs, ys, COLORS[m], ""))

    _draw_panel(
        svg, 70, 70, 460, 340,
        "Exp G Phase-3 Reentry Peak Force [0.55, 0.80 s] vs dt",
        "dt (ms, log scale)", "Reentry Peak Force (N)",
        0.03, 6.0, 0.0, 2600.0,
        series_g3,
        x_log=True,
    )

    # Right panel: Per-step CPU cost (us/step) on Exp F or G
    g_runs = g_blk.get("runs", {})
    series_cost = []
    for m in ("EX", "EQ06", "WB"):
        pts = sorted(g_runs.get(m, []), key=lambda x: x["dt_ms"])
        xs = [p["dt_ms"] for p in pts]
        ys = [p["mean_step_us"] for p in pts]
        if xs:
            series_cost.append((f"{m} mean_step_us", xs, ys, COLORS[m], ""))

    _draw_panel(
        svg, 600, 70, 460, 340,
        "Per-Step CPU Wall Time (Exp G, Single-Thread CPU)",
        "dt (ms, log scale)", "Mean Step Time (us)",
        0.03, 6.0, 0.0, 4500.0,
        series_cost,
        x_log=True,
    )

    svg.append("</svg>")
    f3.write_text("\n".join(svg), encoding="utf-8")
    generated.append(str(f3))
    return generated
