"""Zero-dependency pure-Python SVG plotter for M3.7 audit figures.

Generates 3 required figure classes cleanly without requiring matplotlib:
  1. fig1_dt_convergence.svg         : dt vs max sinkage & peak force for EX / EQ06 / WB (B, E, F)
  2. fig2_representative_timeseries.svg : F_mud_z and max_sinkage time series at 5 ms & 0.625 ms (E, F)
  3. fig3_pred_vs_actual.svg         : WB predictor-vs-actual velocity & viscous force mismatch across dt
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
    "REF": "#2ca02c",
}


def _svg_header(w: int, h: int, title: str) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{w/2:.1f}" y="26" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111">{title}</text>',
    ]


def _draw_panel(
    lines: List[str],
    x0: float,
    y0: float,
    pw: float,
    ph: float,
    title: str,
    xlabel: str,
    ylabel: str,
    series: List[Tuple[str, str, np.ndarray, np.ndarray]],
    log_x: bool = False,
    log_y: bool = False,
) -> None:
    # Collect finite data ranges
    xs_all, ys_all = [], []
    for _, _, xs, ys in series:
        mask = np.isfinite(xs) & np.isfinite(ys)
        if log_x:
            mask &= xs > 0
        if log_y:
            mask &= ys > 0
        if np.any(mask):
            xs_all.append(np.log10(xs[mask]) if log_x else xs[mask])
            ys_all.append(np.log10(ys[mask]) if log_y else ys[mask])
    if not xs_all:
        return
    xmin = float(min(np.min(a) for a in xs_all))
    xmax = float(max(np.max(a) for a in xs_all))
    ymin = float(min(np.min(a) for a in ys_all))
    ymax = float(max(np.max(a) for a in ys_all))
    if abs(xmax - xmin) < 1e-12:
        xmin -= 0.5
        xmax += 0.5
    if abs(ymax - ymin) < 1e-12:
        ymin -= 0.5
        ymax += 0.5
    ypad = 0.08 * (ymax - ymin)
    ymin -= ypad
    ymax += ypad

    def _mx(v: float) -> float:
        return x0 + (v - xmin) / (xmax - xmin) * pw

    def _my(v: float) -> float:
        return y0 + ph - (v - ymin) / (ymax - ymin) * ph

    # Frame & grid
    lines.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#fafafa" stroke="#444" stroke-width="1"/>')
    lines.append(f'<text x="{x0+pw/2:.1f}" y="{y0-8:.1f}" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#222">{title}</text>')
    lines.append(f'<text x="{x0+pw/2:.1f}" y="{y0+ph+34:.1f}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#333">{xlabel}</text>')
    lines.append(f'<text x="{x0-42:.1f}" y="{y0+ph/2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#333" transform="rotate(-90 {x0-42:.1f} {y0+ph/2:.1f})">{ylabel}</text>')

    for k in range(5):
        frac = k / 4.0
        gx = x0 + frac * pw
        gy = y0 + ph - frac * ph
        xv = xmin + frac * (xmax - xmin)
        yv = ymin + frac * (ymax - ymin)
        lines.append(f'<line x1="{gx:.1f}" y1="{y0:.1f}" x2="{gx:.1f}" y2="{y0+ph:.1f}" stroke="#e0e0e0" stroke-width="1"/>')
        lines.append(f'<line x1="{x0:.1f}" y1="{gy:.1f}" x2="{x0+pw:.1f}" y2="{gy:.1f}" stroke="#e0e0e0" stroke-width="1"/>')
        xlbl = f"{10**xv:.3g}" if log_x else f"{xv:.3g}"
        ylbl = f"{10**yv:.2e}" if log_y else f"{yv:.3g}"
        lines.append(f'<text x="{gx:.1f}" y="{y0+ph+15:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#555">{xlbl}</text>')
        lines.append(f'<text x="{x0-6:.1f}" y="{gy+3:.1f}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#555">{ylbl}</text>')

    # Series polylines & markers
    for idx, (label, color, xs, ys) in enumerate(series):
        mask = np.isfinite(xs) & np.isfinite(ys)
        if log_x:
            mask &= xs > 0
        if log_y:
            mask &= ys > 0
        xv = np.log10(xs[mask]) if log_x else xs[mask]
        yv = np.log10(ys[mask]) if log_y else ys[mask]
        if len(xv) == 0:
            continue
        pts = " ".join(f"{_mx(float(a)):.1f},{_my(float(b)):.1f}" for a, b in zip(xv, yv))
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>')
        if len(xv) <= 16:
            for a, b in zip(xv, yv):
                lines.append(f'<circle cx="{_mx(float(a)):.1f}" cy="{_my(float(b)):.1f}" r="3.2" fill="{color}"/>')
        # Legend entry
        lx = x0 + 10
        ly = y0 + 16 + idx * 15
        lines.append(f'<line x1="{lx:.1f}" y1="{ly-4:.1f}" x2="{lx+16:.1f}" y2="{ly-4:.1f}" stroke="{color}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx+20:.1f}" y="{ly:.1f}" font-family="sans-serif" font-size="10" fill="#222">{label}</text>')


def generate_m37_plots(summary: Dict[str, Any], out_dir: Path) -> List[str]:
    """Generate the 3 required M3.7 SVG figures under out_dir/plots/."""
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    created: List[str] = []

    # 1. Fig 1: dt vs Max Sinkage & Peak Force (B, E, F)
    w, h = 1120, 680
    lines = _svg_header(w, h, "M3.7 Fig 1: Step-Size Convergence (Max Sinkage & Peak Vertical Force)")
    panels = [("B_static_dual", summary.get("B")), ("E_fixed_actions", summary.get("E")), ("F_closed_loop", summary.get("F"))]
    for col, (pname, pdata) in enumerate(panels):
        if not pdata:
            continue
        x0 = 75 + col * 355
        s_sink, s_peak = [], []
        for method in ("EX", "EQ06", "WB"):
            runs = pdata["runs"].get(method, [])
            dts = np.array([r["dt_ms"] for r in runs], dtype=np.float64)
            sinks = np.array([r["max_sinkage_mm"] if r["max_sinkage_mm"] is not None else np.nan for r in runs], dtype=np.float64)
            peaks = np.array([min(r["peak_force_N"], 1500.0) if r["peak_force_N"] is not None else np.nan for r in runs], dtype=np.float64)
            s_sink.append((method, COLORS[method], dts, sinks))
            s_peak.append((method, COLORS[method], dts, peaks))
        _draw_panel(lines, x0, 68, 280, 235, f"{pname}: Max Sinkage", "dt (ms, log10)", "max_sinkage (mm)", s_sink, log_x=True)
        _draw_panel(lines, x0, 385, 280, 235, f"{pname}: Peak Fz (cap 1500N)", "dt (ms, log10)", "peak_force (N)", s_peak, log_x=True)
    lines.append("</svg>")
    f1 = plot_dir / "fig1_dt_convergence.svg"
    f1.write_text("\n".join(lines), encoding="utf-8")
    created.append(str(f1))

    # 2. Fig 2: Representative Time Series (E & F at 5 ms and 0.625 ms vs EX 0.078125 ms)
    w2, h2 = 1120, 680
    lines2 = _svg_header(w2, h2, "M3.7 Fig 2: Representative Time Series (E Fixed Actions & F Closed Loop)")
    for row, cid in enumerate(("E_fixed_actions", "F_closed_loop")):
        y0 = 68 + row * 315
        for col, dt_tag in enumerate(("5ms", "0p625ms")):
            x0 = 75 + col * 525
            ser = []
            for method in ("EX", "EQ06", "WB"):
                p = out_dir / "traces" / cid / method / f"dt_{dt_tag}.npz"
                if p.is_file():
                    d = np.load(p)
                    t = d["t_start_s"]
                    f = np.clip(d["F_mud_z_total_N"], -600.0, 1200.0)
                    stride = max(1, len(t) // 400)
                    ser.append((f"{method} {dt_tag}", COLORS[method], t[::stride], f[::stride]))
            p_ref = out_dir / "traces" / cid / "EX" / "dt_0p078125ms.npz"
            if p_ref.is_file():
                dr = np.load(p_ref)
                tr = dr["t_start_s"]
                fr = np.clip(dr["F_mud_z_total_N"], -600.0, 1200.0)
                stride = max(1, len(tr) // 400)
                ser.append(("EX 0.078ms ref", COLORS["REF"], tr[::stride], fr[::stride]))
            _draw_panel(lines2, x0, y0, 440, 235, f"{cid} @ {dt_tag} (clipped [-600,1200]N)", "time (s)", "F_mud_z_total (N)", ser)
    lines2.append("</svg>")
    f2 = plot_dir / "fig2_representative_timeseries.svg"
    f2.write_text("\n".join(lines2), encoding="utf-8")
    created.append(str(f2))

    # 3. Fig 3: WB Predictor vs Actual Velocity & Viscous Force Mismatch across dt
    w3, h3 = 1040, 400
    lines3 = _svg_header(w3, h3, "M3.7 Fig 3: WB Predictor vs Actual Mismatch Across Step Sizes")
    ser_v, ser_f = [], []
    for cid, col_hex in (("B_static_dual", "#2ca02c"), ("E_fixed_actions", "#1f77b4"), ("F_closed_loop", "#9467bd")):
        key = cid[0]
        pdata = summary.get(key)
        if not pdata:
            continue
        runs = pdata["runs"].get("WB", [])
        dts = np.array([r["dt_ms"] for r in runs], dtype=np.float64)
        v_rms = np.array([max(r["v_pred_err_rms"], 1e-16) for r in runs], dtype=np.float64)
        f_rms = np.array([max(r["visc_force_mismatch_rms_N"], 1e-16) for r in runs], dtype=np.float64)
        ser_v.append((cid, col_hex, dts, v_rms))
        ser_f.append((cid, col_hex, dts, f_rms))
    _draw_panel(lines3, 80, 75, 410, 255, "WB |v_pred - v_actual| RMS", "dt (ms, log10)", "v_err RMS (log10)", ser_v, log_x=True, log_y=True)
    _draw_panel(lines3, 580, 75, 410, 255, "WB |f_visc - (-c J v_act)| RMS", "dt (ms, log10)", "force mismatch N (log10)", ser_f, log_x=True, log_y=True)
    lines3.append("</svg>")
    f3 = plot_dir / "fig3_pred_vs_actual.svg"
    f3.write_text("\n".join(lines3), encoding="utf-8")
    created.append(str(f3))

    return created
