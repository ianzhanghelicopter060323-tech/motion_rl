"""M3.8 Key Figures Generator (zero-dependency pure-Python SVG)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def _svg_line_chart(
    width: int,
    height: int,
    title: str,
    xlabel: str,
    ylabel: str,
    series: Sequence[Tuple[str, str, Sequence[Tuple[float, float]]]],
    log_x: bool = False,
    log_y: bool = False,
    invert_x: bool = False,
    hline: float | None = None,
    hline_label: str = "",
) -> str:
    pad_l, pad_r, pad_t, pad_b = 75, 195, 42, 55
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    all_x = [x for _, _, pts in series for x, _ in pts if math.isfinite(x) and (not log_x or x > 0)]
    all_y = [y for _, _, pts in series for _, y in pts if math.isfinite(y) and (not log_y or y > 0)]
    if hline is not None and (not log_y or hline > 0):
        all_y.append(hline)
    if not all_x or not all_y:
        return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"></svg>'

    tx = (lambda v: math.log10(v)) if log_x else (lambda v: v)
    ty = (lambda v: math.log10(v)) if log_y else (lambda v: v)
    xmin, xmax = min(tx(x) for x in all_x), max(tx(x) for x in all_x)
    ymin, ymax = min(ty(y) for y in all_y), max(ty(y) for y in all_y)
    if abs(xmax - xmin) < 1e-12:
        xmax = xmin + 1.0
    if abs(ymax - ymin) < 1e-12:
        ymax = ymin + 1.0
    xpad = 0.06 * (xmax - xmin)
    ypad = 0.08 * (ymax - ymin)
    xmin -= xpad
    xmax += xpad
    ymin -= ypad
    ymax += ypad

    def map_x(v: float) -> float:
        u = (tx(v) - xmin) / (xmax - xmin)
        if invert_x:
            u = 1.0 - u
        return pad_l + u * pw

    def map_y(v: float) -> float:
        u = (ty(v) - ymin) / (ymax - ymin)
        return pad_t + (1.0 - u) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" style="background:#ffffff;font-family:Arial,sans-serif">',
        f'<text x="{pad_l + pw/2:.1f}" y="24" text-anchor="middle" font-size="14" font-weight="bold" fill="#222">{title}</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#ccc"/>',
    ]

    # Grid & ticks
    for i in range(5):
        frac = i / 4.0
        yv = ymin + frac * (ymax - ymin)
        yy = pad_t + (1.0 - frac) * ph
        val = (10.0 ** yv) if log_y else yv
        lines.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l+pw}" y2="{yy:.1f}" stroke="#e5e5e5"/>')
        lines.append(f'<text x="{pad_l-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#444">{val:.3g}</text>')

        xv = xmin + frac * (xmax - xmin)
        xx = pad_l + (1.0 - frac if invert_x else frac) * pw
        xval = (10.0 ** xv) if log_x else xv
        lines.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t+ph}" stroke="#e5e5e5"/>')
        lines.append(f'<text x="{xx:.1f}" y="{pad_t+ph+16}" text-anchor="middle" font-size="10" fill="#444">{xval:.3g}</text>')

    lines.append(f'<text x="{pad_l + pw/2:.1f}" y="{height-12}" text-anchor="middle" font-size="12" fill="#222">{xlabel}</text>')
    lines.append(f'<text x="18" y="{pad_t + ph/2:.1f}" text-anchor="middle" font-size="12" fill="#222" transform="rotate(-90 18 {pad_t + ph/2:.1f})">{ylabel}</text>')

    if hline is not None:
        hy = map_y(hline)
        lines.append(f'<line x1="{pad_l}" y1="{hy:.1f}" x2="{pad_l+pw}" y2="{hy:.1f}" stroke="#333" stroke-dasharray="5,4" stroke-width="1.3"/>')
        lines.append(f'<text x="{pad_l+pw-4}" y="{hy-4:.1f}" text-anchor="end" font-size="10" fill="#333">{hline_label}</text>')

    for idx, (name, col, pts) in enumerate(series):
        valid_pts = [(map_x(x), map_y(y)) for x, y in pts if math.isfinite(x) and math.isfinite(y) and (not log_x or x > 0) and (not log_y or y > 0)]
        if not valid_pts:
            continue
        pstr = " ".join(f"{px:.1f},{py:.1f}" for px, py in valid_pts)
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{pstr}"/>')
        for px, py in valid_pts:
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{col}"/>')
        ly = pad_t + 16 + idx * 18
        lx = pad_l + pw + 12
        lines.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+18}" y2="{ly-4}" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx+24}" y="{ly}" font-size="10.5" fill="#222">{name}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def generate_m38_plots(r01_dir: Path) -> List[str]:
    plots_dir = r01_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    # 1. Part A1: H1 Peak Force vs dt
    a1_csv = r01_dir / "part_a" / "part_a1_h1_summary.csv"
    if a1_csv.exists():
        rows = _read_csv(a1_csv)
        ser = []
        for m, col in (("EX", "#d62728"), ("WB", "#1f77b4")):
            sub = sorted([r for r in rows if r["method"] == m], key=lambda x: float(x["dt_ms"]), reverse=True)
            ser.append((m, col, [(float(r["dt_ms"]), float(r["peak_force_N"])) for r in sub]))
        svg = _svg_line_chart(760, 380, "Part A1: H1 Guided Rig Peak Force vs Substep dt", "Substep dt (ms)", "Global Peak Force (N)", ser, log_x=True, invert_x=True)
        p1 = plots_dir / "part_a1_h1_convergence.svg"
        p1.write_text(svg, encoding="utf-8")
        generated.append(str(p1))

    # 2. Part B: Accuracy vs Cost on B_static_dual & G_pullout_reentry
    b_csv = r01_dir / "part_b" / "part_b_comparison.csv"
    if b_csv.exists():
        rows = _read_csv(b_csv)
        colors = {"EX": "#d62728", "WB": "#1f77b4", "WB_CN": "#ff7f0e", "WB_CN_BE": "#2ca02c", "WB_ADAPT": "#9467bd"}
        for cid, fname in (("B_static_dual", "part_b_accuracy_vs_cost_B.svg"), ("G_pullout_reentry", "part_b_accuracy_vs_cost_G.svg")):
            ser = []
            for m, col in colors.items():
                sub = [r for r in rows if r["case_id"] == cid and r["method"] == m and r["is_valid"] == "True" and r["vs_ex_peak_rel"] not in ("", "None", "null")]
                sub = sorted(sub, key=lambda x: float(x["wall_s_per_sim_s"]))
                pts = [(float(r["wall_s_per_sim_s"]), max(float(r["vs_ex_peak_rel"]) * 100.0, 0.01)) for r in sub]
                ser.append((m, col, pts))
            svg = _svg_line_chart(760, 380, f"Part B ({cid}): Peak Error vs CPU Cost", "CPU Cost (wall s / sim s)", "Peak Force Rel. Error (%)", ser, log_x=True, log_y=True, hline=5.0, hline_label="5% gate")
            p = plots_dir / fname
            p.write_text(svg, encoding="utf-8")
            generated.append(str(p))

    # 3. Part F: Batched Throughput (CPU & CUDA)
    for tag, title in (("cpu", "Part F (CPU): Batched Throughput vs Batch Size"), ("cuda", "Part F (CUDA T600): Batched Throughput vs Batch Size")):
        f_csv = r01_dir / "part_ef" / f"part_f_bench_{tag}.csv"
        if not f_csv.exists():
            continue
        rows = _read_csv(f_csv)
        specs = [
            ("float32", "direct43_assemble_solve", "Direct43 (fp32)", "#d62728"),
            ("float32", "woodbury16_assemble_solve", "Woodbury16 (fp32)", "#1f77b4"),
            ("float32", "foot6d_assemble_solve", "Foot6D (fp32)", "#2ca02c"),
            ("float64", "direct43_assemble_solve", "Direct43 (fp64)", "#ff9896"),
            ("float64", "foot6d_assemble_solve", "Foot6D (fp64)", "#98df8a"),
        ]
        if tag == "cuda":
            specs.append(("float32", "foot6d_h2d_solve_d2h", "Foot6D+H2D/D2H (fp32)", "#9467bd"))
        ser = []
        for dt_n, bn, lbl, col in specs:
            sub = sorted([r for r in rows if r["dtype"] == dt_n and r["benchmark"] == bn and r["status"] == "OK"], key=lambda x: int(x["batch_size"]))
            if sub:
                ser.append((lbl, col, [(float(r["batch_size"]), float(r["env_steps_per_s"])) for r in sub]))
        svg = _svg_line_chart(800, 400, title, "Batch Size B", "Throughput (env-steps / s)", ser, log_x=True, log_y=True)
        p = plots_dir / f"part_f_throughput_{tag}.svg"
        p.write_text(svg, encoding="utf-8")
        generated.append(str(p))

    return generated
