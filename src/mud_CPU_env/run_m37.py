"""CLI runner for M3.7 A-H whole-body semi-implicit MuJoCo continuous-motion verification.

Usage:
    # Fast smoke verification (< 30 s)
    PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
        /home/ian/.cache/m35-ace25f/bin/python -m mud_CPU_env.run_m37 --mode quick --output-dir runs/g1_mud/m37_7e5062/quick_check

    # Full A-H verification matrix
    PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
        /home/ian/.cache/m35-ace25f/bin/python -m mud_CPU_env.run_m37 --mode full --output-dir runs/g1_mud/m37_7e5062/r01
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Any, Dict, List

import torch

from mud_CPU_env.exp_d_mujoco import DEFAULT_CKPT_PATH, StandaloneDualActor
from mud_CPU_env.m37_coupling import M37_DT_MS_ALL
from mud_CPU_env.m37_experiments import (
    run_exp_a,
    run_exp_b,
    run_exp_c,
    run_exp_d,
    run_exp_e,
    run_exp_f,
    run_exp_g,
    run_exp_h,
)
from mud_CPU_env.m37_plots import generate_m37_plots
from mud_CPU_env.metrics import sanitize_json_value


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _flatten_runs_csv(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def _add(runs_dict: Dict[str, List[Dict[str, Any]]]) -> None:
        for _, rlist in runs_dict.items():
            for r in rlist:
                row = dict(r)
                row["anomaly_flags"] = ";".join(row.get("anomaly_flags", []))
                rows.append(row)

    for k in ("B", "E", "F", "G"):
        if k in summary and "runs" in summary[k]:
            _add(summary[k]["runs"])
    if "C" in summary:
        _add(summary["C"]["left"]["runs"])
        _add(summary["C"]["right"]["runs"])
    if "D" in summary:
        for _, p in summary["D"].items():
            _add(p["runs"])
    return rows


def _flatten_gates_csv(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def _add_gates(gates_dict: Dict[str, List[Dict[str, Any]]]) -> None:
        for _, glist in gates_dict.items():
            for g in glist:
                vh = g.get("vs_half") or {}
                vq = g.get("vs_quarter") or {}
                ve = g.get("vs_ex_ref") or {}
                rows.append(
                    {
                        "case_id": g["case_id"],
                        "method": g["method"],
                        "dt_ms": g["dt_ms"],
                        "candidate_valid": g["candidate_valid"],
                        "pass_self_4gates": g["pass_self_4gates"],
                        "pass_vs_ex_4gates": g["pass_vs_ex_4gates"],
                        "pass_all_4gates": g["pass_all_4gates"],
                        "h2_sink_diff_mm": vh.get("max_sinkage_diff_mm"),
                        "h2_peak_rel": vh.get("peak_force_rel_diff"),
                        "h2_net_rel": vh.get("net_impulse_rel_diff"),
                        "h2_pelvis_mm": vh.get("final_pelvis_z_diff_mm"),
                        "h4_sink_diff_mm": vq.get("max_sinkage_diff_mm"),
                        "h4_peak_rel": vq.get("peak_force_rel_diff"),
                        "h4_net_rel": vq.get("net_impulse_rel_diff"),
                        "h4_pelvis_mm": vq.get("final_pelvis_z_diff_mm"),
                        "ex_ref_dt_ms": ve.get("ref_dt_ms"),
                        "ex_sink_diff_mm": ve.get("max_sinkage_diff_mm"),
                        "ex_peak_rel": ve.get("peak_force_rel_diff"),
                        "ex_net_rel": ve.get("net_impulse_rel_diff"),
                        "ex_pelvis_mm": ve.get("final_pelvis_z_diff_mm"),
                    }
                )

    for k in ("B", "E", "F", "G"):
        if k in summary and "gates" in summary[k]:
            _add_gates(summary[k]["gates"])
    if "C" in summary:
        _add_gates(summary["C"]["left"]["gates"])
        _add_gates(summary["C"]["right"]["gates"])
    if "D" in summary:
        for _, p in summary["D"].items():
            _add_gates(p["gates"])
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run M3.7 A-H whole-body semi-implicit MuJoCo verification.")
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/g1_mud/m37_7e5062/r01"))
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    ckpt = torch.load(DEFAULT_CKPT_PATH, map_location="cpu", weights_only=False)
    actor = StandaloneDualActor(ckpt["model_state_dict"])

    quick = args.mode == "quick"
    dts_8 = (5.0, 1.25, 0.625, 0.3125, 0.15625) if quick else M37_DT_MS_ALL
    dts_7 = (5.0, 1.25, 0.625, 0.3125, 0.15625) if quick else M37_DT_MS_ALL[:-1]

    summary: Dict[str, Any] = {"mode": args.mode, "dt_grid_main": list(dts_8)}

    print("[M3.7] Running A (no-mud degeneracy & M3.5 EX reproduction)...", flush=True)
    summary["A"] = run_exp_a(out_dir, actor)

    print("[M3.7] Running B (dual-foot static 0.4s)...", flush=True)
    summary["B"] = run_exp_b(out_dir, dt_ms_list=dts_8)

    print("[M3.7] Running C (single-foot eccentric left/right mirror)...", flush=True)
    summary["C"] = run_exp_c(out_dir, dt_ms_list=dts_7)

    print("[M3.7] Running D (pitch perturbation +-1e-6 / +-1e-3 rad)...", flush=True)
    summary["D"] = run_exp_d(out_dir, dt_ms_list=dts_7)

    print("[M3.7] Running E (fixed M3 20 actions 0.4s)...", flush=True)
    summary["E"] = run_exp_e(out_dir, dt_ms_list=dts_8)

    print("[M3.7] Running F (closed-loop Exp09 policy 0.4s)...", flush=True)
    summary["F"] = run_exp_f(out_dir, actor, dt_ms_list=dts_8)

    print("[M3.7] Running G (pullout-airborne-reentry 0.8s)...", flush=True)
    summary["G"] = run_exp_g(out_dir, dt_ms_list=dts_7)

    print("[M3.7] Running H (repeated cyclic 10x + extended policy replay)...", flush=True)
    summary["H"] = run_exp_h(out_dir, actor, quick=quick)

    summary["total_wall_time_s"] = time.perf_counter() - t0
    plots = generate_m37_plots(summary, out_dir)
    summary["plots"] = plots

    clean = sanitize_json_value(summary)
    with (out_dir / "m37_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(clean, fp, indent=2, allow_nan=False)

    _write_csv(out_dir / "m37_all_runs.csv", _flatten_runs_csv(clean))
    _write_csv(out_dir / "m37_all_gates.csv", _flatten_gates_csv(clean))

    print(f"[M3.7] Completed ({args.mode}) in {summary['total_wall_time_s']:.1f}s -> {out_dir}", flush=True)
    for k in ("B", "E", "F", "G"):
        for m in ("EX", "EQ06", "WB"):
            p_all = [g["dt_ms"] for g in clean[k]["gates"][m] if g["pass_all_4gates"]]
            p_self = [g["dt_ms"] for g in clean[k]["gates"][m] if g["pass_self_4gates"]]
            print(f"  {k} | {m:4s} | pass_self={p_self} | pass_all(self+EX_ref)={p_all}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
