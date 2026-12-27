"""CLI entry point for M3.7-R supplementary verification suite (R1-R6).

Usage:
  # Quick smoke check (~60 s)
  PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
    /home/ian/.cache/m35-ace25f/bin/python -m mud_CPU_env.run_m37r --mode quick --output-dir runs/g1_mud/m37r_5ae0f2/quick_check

  # Full R1-R6 verification (~12 min)
  PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
    /home/ian/.cache/m35-ace25f/bin/python -m mud_CPU_env.run_m37r --mode full --output-dir runs/g1_mud/m37r_5ae0f2/r01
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
from mud_CPU_env.m37r_experiments import (
    run_r1_rejudge_r01_222,
    run_r2_h1_cycles,
    run_r3_iteration_study,
    run_r5_r6_full_matrix,
)
from mud_CPU_env.m37r_plots import generate_m37r_plots
from mud_CPU_env.m37r_r4_limits import run_r4_joint_limit_controlled_study
from mud_CPU_env.metrics import sanitize_json_value


def _write_flat_csvs(r5r6: Dict[str, Any], out_dir: Path) -> None:
    cases: List[Dict[str, Any]] = [
        r5r6["B"],
        r5r6["C"]["left"],
        r5r6["C"]["right"],
        r5r6["E"],
        r5r6["F"],
        r5r6["G"],
    ]
    for k, v in r5r6["D"].items():
        if k != "D_pert_0_alias_of_B":
            cases.append(v)

    run_rows: List[Dict[str, Any]] = []
    gate_rows: List[Dict[str, Any]] = []
    for c in cases:
        for m in ("EX", "EQ06", "WB"):
            for r in c["runs"][m]:
                row = dict(r)
                row["anomaly_flags"] = ";".join(row.get("anomaly_flags", []))
                run_rows.append(row)
            for g in c["gates"][m]:
                vh = g.get("vs_half") or {}
                vq = g.get("vs_quarter") or {}
                ve = g.get("vs_ex_ref") or {}
                gate_rows.append(
                    {
                        "case_id": g["case_id"],
                        "method": g["method"],
                        "dt_ms": g["dt_ms"],
                        "candidate_valid": g["candidate_valid"],
                        "has_both_refs": g["has_both_refs"],
                        "ex_ref_usable": g["ex_ref_usable"],
                        "pass_self_4gates": g["pass_self_4gates"],
                        "pass_vs_ex_4gates": g["pass_vs_ex_4gates"],
                        "pass_all_4gates": g["pass_all_4gates"],
                        "numeric_verdict": g["numeric_verdict"],
                        "physical_status": g["physical_status"],
                        "event_status": g["event_status"],
                        "iteration_status": g["iteration_status"],
                        "overall_verdict": g["overall_verdict"],
                        "recommended_pass": g["recommended_pass"],
                        "status_reason": g["status_reason"] or "",
                        "h2_sink_mm": vh.get("max_sinkage_diff_mm"),
                        "h2_peak_rel": vh.get("peak_force_rel_diff"),
                        "h2_net_rel": vh.get("net_impulse_rel_diff"),
                        "h2_pelvis_mm": vh.get("final_pelvis_z_diff_mm"),
                        "h4_sink_mm": vq.get("max_sinkage_diff_mm"),
                        "h4_peak_rel": vq.get("peak_force_rel_diff"),
                        "h4_net_rel": vq.get("net_impulse_rel_diff"),
                        "h4_pelvis_mm": vq.get("final_pelvis_z_diff_mm"),
                        "ex_ref_dt_ms": ve.get("ref_dt_ms"),
                        "ex_sink_mm": ve.get("max_sinkage_diff_mm"),
                        "ex_peak_rel": ve.get("peak_force_rel_diff"),
                        "ex_net_rel": ve.get("net_impulse_rel_diff"),
                        "ex_pelvis_mm": ve.get("final_pelvis_z_diff_mm"),
                    }
                )

    with (out_dir / "m37r_all_runs.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(run_rows[0].keys()))
        w.writeheader()
        w.writerows(run_rows)

    with (out_dir / "m37r_all_gates.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(gate_rows[0].keys()))
        w.writeheader()
        w.writerows(gate_rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run M3.7-R supplementary verification suite (R1-R6)")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    quick = args.mode == "quick"
    t0 = time.perf_counter()

    ckpt = torch.load(DEFAULT_CKPT_PATH, map_location="cpu", weights_only=False)
    actor = StandaloneDualActor(ckpt["model_state_dict"])

    print("[M3.7-R] Running R1 (re-judge original 222 rows under strict gates)...", flush=True)
    r1 = run_r1_rejudge_r01_222(out_dir)

    print("[M3.7-R] Running R2 (H1 legacy regression, free attempt, guided-rig 10 cycles)...", flush=True)
    r2 = run_r2_h1_cycles(out_dir, quick=quick)

    print("[M3.7-R] Running R3 (normal-tangential iteration study 10 vs 50)...", flush=True)
    r3 = run_r3_iteration_study(out_dir, actor=actor, quick=quick)

    print("[M3.7-R] Running R4 (same-state joint-limit controlled comparison on G 0.625 ms)...", flush=True)
    r4 = run_r4_joint_limit_controlled_study(dt_ms=0.625, duration_s=0.80, max_pc_iters=10)
    (out_dir / "r4_joint_limit_study.json").write_text(json.dumps(r4, indent=2, allow_nan=False), encoding="utf-8")

    print("[M3.7-R] Running R5/R6 (C/D/G full grids + B/E/F regression)...", flush=True)
    r5r6 = run_r5_r6_full_matrix(out_dir, actor=actor, quick=quick)
    _write_flat_csvs(r5r6, out_dir)

    summary = sanitize_json_value(
        {
            "task_id": "motion-rl-m37r-20261225-191254-5ae0f2",
            "mode": args.mode,
            "total_wall_time_s": time.perf_counter() - t0,
            "R1": r1,
            "R2": r2,
            "R3": r3,
            "R4": r4,
            "R5": {"C": r5r6["C"], "D": r5r6["D"], "G": r5r6["G"]},
            "R6": {"B": r5r6["B"], "E": r5r6["E"], "F": r5r6["F"]},
        }
    )
    plots = generate_m37r_plots(summary, out_dir)
    summary["plots"] = plots

    (out_dir / "m37r_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[M3.7-R] Completed mode={args.mode} in {summary['total_wall_time_s']:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
