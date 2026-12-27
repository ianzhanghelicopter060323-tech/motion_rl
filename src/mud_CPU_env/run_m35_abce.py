"""CLI runner for M3.5 Phase 1 CPU experiments (A, B, C, E).

Usage:
    PYTHONPATH=src OMP_NUM_THREADS=1 ~/miniconda3/envs/motion-rl/bin/python \
        -m mud_CPU_env.run_m35_abce --output-dir runs/g1_mud/m35_ace25f/agy_r1
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from mud_CPU_env.exp_a_prescribed import run_exp_a_suite
from mud_CPU_env.exp_b_1dof import run_exp_b_suite
from mud_CPU_env.exp_c_3dof import run_exp_c_suite
from mud_CPU_env.exp_e_compare import build_exp_e_summary
from mud_CPU_env.metrics import DEFAULT_DT_MS, ENGINEERING_GATES, GateComparison, RunMetrics, sanitize_json_value


def _dt_tag(dt_ms: float) -> str:
    return f"{dt_ms:g}ms".replace(".", "p")


def _save_traces(out_dir: Path, case_id: str, integrator: str, metrics_list: List[RunMetrics], traces_list: List[Dict[str, np.ndarray]]) -> None:
    sub = out_dir / "traces" / case_id / integrator
    sub.mkdir(parents=True, exist_ok=True)
    for m, tr in zip(metrics_list, traces_list):
        fname = sub / f"dt_{_dt_tag(m.dt_ms)}.npz"
        np.savez_compressed(
            fname,
            dt_ms=np.float64(m.dt_ms),
            dt_s=np.float64(m.dt_s),
            is_finite=np.bool_(m.is_finite),
            diverged=np.bool_(m.diverged),
            **tr,
        )


def _flatten_metrics_rows(exp_a: Dict[str, Any], exp_b: Dict[str, Any], exp_c: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for case_id, payload in exp_a.items():
        for m in payload["metrics"]:
            d = m.to_dict()
            d["anomaly_flags"] = ";".join(d["anomaly_flags"])
            rows.append(d)
    for group in (exp_b, exp_c):
        for case_id, payload in group.items():
            for integ, idata in payload["integrators"].items():
                for m in idata["metrics"]:
                    d = m.to_dict()
                    d["anomaly_flags"] = ";".join(d["anomaly_flags"])
                    rows.append(d)
    return rows


def _flatten_gates_rows(exp_a: Dict[str, Any], exp_b: Dict[str, Any], exp_c: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def _add_gates(gates: List[GateComparison]) -> None:
        for g in gates:
            vh = g.vs_half
            vq = g.vs_quarter
            rows.append(
                {
                    "case_id": g.case_id,
                    "integrator": g.integrator,
                    "dt_ms": g.dt_ms,
                    "candidate_valid": g.candidate_valid,
                    "has_both_refs": g.has_both_refs,
                    "pass_both_refs": g.pass_both_refs,
                    "reject_reasons": ";".join(g.reject_reasons),
                    "h2_ref_dt_ms": vh.ref_dt_ms if vh else None,
                    "h2_sink_diff_mm": vh.max_sinkage_diff_mm if vh else None,
                    "h2_peak_rel_diff": vh.peak_force_rel_diff if vh else None,
                    "h2_net_imp_rel_diff": vh.net_impulse_rel_diff if vh else None,
                    "h2_net_imp_near_zero": vh.net_impulse_near_zero if vh else None,
                    "h2_neg_imp_abs_diff_Ns": vh.neg_impulse_abs_diff_Ns if vh else None,
                    "h2_pitch_diff_deg": vh.max_abs_pitch_diff_deg if vh else None,
                    "h2_roll_diff_deg": vh.max_abs_roll_diff_deg if vh else None,
                    "h2_z_rmse_mm": vh.common_grid_z_rmse_mm if vh else None,
                    "h2_F_rmse_N": vh.common_grid_F_rmse_N if vh else None,
                    "h2_pass": vh.pass_all if vh else False,
                    "h4_ref_dt_ms": vq.ref_dt_ms if vq else None,
                    "h4_sink_diff_mm": vq.max_sinkage_diff_mm if vq else None,
                    "h4_peak_rel_diff": vq.peak_force_rel_diff if vq else None,
                    "h4_net_imp_rel_diff": vq.net_impulse_rel_diff if vq else None,
                    "h4_net_imp_near_zero": vq.net_impulse_near_zero if vq else None,
                    "h4_neg_imp_abs_diff_Ns": vq.neg_impulse_abs_diff_Ns if vq else None,
                    "h4_pitch_diff_deg": vq.max_abs_pitch_diff_deg if vq else None,
                    "h4_roll_diff_deg": vq.max_abs_roll_diff_deg if vq else None,
                    "h4_z_rmse_mm": vq.common_grid_z_rmse_mm if vq else None,
                    "h4_F_rmse_N": vq.common_grid_F_rmse_N if vq else None,
                    "h4_pass": vq.pass_all if vq else False,
                }
            )

    for payload in exp_a.values():
        _add_gates(payload["gates"])
    for group in (exp_b, exp_c):
        for payload in group.values():
            for idata in payload["integrators"].values():
                _add_gates(idata["gates"])
    return rows


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M3.5 Phase 1 CPU experiments A/B/C/E.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/g1_mud/m35_ace25f/agy_r1"),
        help="Output directory for traces, JSON, and CSV summaries.",
    )
    parser.add_argument(
        "--skip-traces",
        action="store_true",
        help="Skip writing NPZ time-series files (for quick dry checks).",
    )
    args = parser.parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_a = run_exp_a_suite(DEFAULT_DT_MS)
    exp_b = run_exp_b_suite(DEFAULT_DT_MS)
    exp_c = run_exp_c_suite(DEFAULT_DT_MS)
    exp_e = build_exp_e_summary(exp_b, exp_c)

    if not args.skip_traces:
        for case_id, payload in exp_a.items():
            _save_traces(out_dir, case_id, "prescribed_raw_d4a", payload["metrics"], payload["traces"])
        for group in (exp_b, exp_c):
            for case_id, payload in group.items():
                for integ, idata in payload["integrators"].items():
                    _save_traces(out_dir, case_id, integ, idata["metrics"], idata["traces"])

    metrics_rows = _flatten_metrics_rows(exp_a, exp_b, exp_c)
    gates_rows = _flatten_gates_rows(exp_a, exp_b, exp_c)
    _write_csv(out_dir / "metrics_summary.csv", metrics_rows)
    _write_csv(out_dir / "gates_summary.csv", gates_rows)

    summary_json = {
        "dt_ms_grid": list(DEFAULT_DT_MS),
        "engineering_gates": ENGINEERING_GATES,
        "exp_a": {
            cid: {
                "metrics": [m.to_dict() for m in p["metrics"]],
                "gates": [g.to_dict() for g in p["gates"]],
            }
            for cid, p in exp_a.items()
        },
        "exp_b": {
            cid: {
                "config": asdict(p["config"]),
                "integrators": {
                    integ: {
                        "metrics": [m.to_dict() for m in idata["metrics"]],
                        "gates": [g.to_dict() for g in idata["gates"]],
                    }
                    for integ, idata in p["integrators"].items()
                },
            }
            for cid, p in exp_b.items()
        },
        "exp_c": {
            cid: {
                "config": asdict(p["config"]),
                "integrators": {
                    integ: {
                        "metrics": [m.to_dict() for m in idata["metrics"]],
                        "gates": [g.to_dict() for g in idata["gates"]],
                    }
                    for integ, idata in p["integrators"].items()
                },
            }
            for cid, p in exp_c.items()
        },
        "exp_e": exp_e,
    }
    with (out_dir / "m35_abce_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(sanitize_json_value(summary_json), fp, indent=2, allow_nan=False)

    print(f"Saved M3.5 A/B/C/E results to {out_dir}")
    for cid, comp in exp_e["case_comparisons"].items():
        print(
            f"  {cid:20s} | exp_pass={comp['explicit_coarsest_pass_dt_ms']} ms "
            f"(invalid={comp['explicit_invalid_dts_ms']}) | "
            f"semi_imp_pass={comp['semi_implicit_coarsest_pass_dt_ms']} ms "
            f"(invalid={comp['semi_implicit_invalid_dts_ms']})"
        )


if __name__ == "__main__":
    main()
