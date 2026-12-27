"""CLI runner for M3.5 Phase D (CPU MuJoCo D0 / D1 / D2 cross-diagnosis).

Usage:
    PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        /home/ian/.cache/m35-ace25f/bin/python -m mud_CPU_env.run_m35_d \
        --output-dir runs/g1_mud/m35_ace25f/agy_d1
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from mud_CPU_env.exp_d_mujoco import (
    DEFAULT_CKPT_PATH,
    DEFAULT_M3_CONTROL_NPZ,
    DEFAULT_META_PATH,
    DEFAULT_XML_PATH,
    D_M3_GATES,
    StandaloneDualActor,
    audit_mujoco_model,
    check_archived_policy_replay_parity,
    evaluate_d_m3_gates,
    run_d0_single,
    run_d1_or_d2_single,
)
from mud_CPU_env.metrics import DEFAULT_DT_MS, sanitize_json_value


def _dt_tag(dt_ms: float) -> str:
    return f"{dt_ms:g}ms".replace(".", "p")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M3.5 Phase D (MuJoCo CPU D0/D1/D2).")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/g1_mud/m35_ace25f/agy_d1"))
    parser.add_argument("--skip-traces", action="store_true")
    args = parser.parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    model_audit = audit_mujoco_model(DEFAULT_XML_PATH, meta)
    policy_parity = check_archived_policy_replay_parity(DEFAULT_M3_CONTROL_NPZ, DEFAULT_CKPT_PATH, n_steps=20)

    ckpt = torch.load(DEFAULT_CKPT_PATH, map_location="cpu", weights_only=False)
    actor = StandaloneDualActor(ckpt["model_state_dict"])

    # D0: 20 ms no-mud, no-ground fixed first action
    d0_summaries: List[Dict[str, Any]] = []
    d0_traces_by_dt: Dict[float, Dict[str, np.ndarray]] = {}
    for dt_ms in DEFAULT_DT_MS:
        s0, tr0 = run_d0_single(dt_ms=dt_ms)
        d0_summaries.append(s0)
        d0_traces_by_dt[dt_ms] = tr0
        if not args.skip_traces:
            sub = out_dir / "traces" / "D0_nomud_20ms"
            sub.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(sub / f"dt_{_dt_tag(dt_ms)}.npz", dt_ms=np.float64(dt_ms), **tr0)

    # D0 cross-dt diffs relative to finest dt (0.078125 ms)
    ref0 = d0_summaries[-1]
    for s0 in d0_summaries:
        s0["left_foot_z_diff_vs_finest_mm"] = (s0["left_foot_z_end_m"] - ref0["left_foot_z_end_m"]) * 1000.0
        s0["right_foot_z_diff_vs_finest_mm"] = (s0["right_foot_z_end_m"] - ref0["right_foot_z_end_m"]) * 1000.0
        s0["left_foot_vz_diff_vs_finest_mps"] = s0["left_foot_vz_end_mps"] - ref0["left_foot_vz_end_mps"]
        s0["pelvis_z_diff_vs_finest_mm"] = (s0["pelvis_z_end_m"] - ref0["pelvis_z_end_m"]) * 1000.0

    # D1 & D2: 0.40 s with raw W25 mud force
    d1_metrics, d2_metrics = [], []
    d1_traces_by_dt, d2_traces_by_dt = {}, {}
    for dt_ms in DEFAULT_DT_MS:
        m1, tr1 = run_d1_or_d2_single("D1_fixed_action_mud", dt_ms=dt_ms)
        d1_metrics.append(m1)
        d1_traces_by_dt[dt_ms] = tr1

        m2, tr2 = run_d1_or_d2_single("D2_closed_loop_mud", dt_ms=dt_ms, actor=actor)
        d2_metrics.append(m2)
        d2_traces_by_dt[dt_ms] = tr2

        if not args.skip_traces:
            for m_obj, tr_obj in ((m1, tr1), (m2, tr2)):
                sub = out_dir / "traces" / m_obj.mode
                sub.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(sub / f"dt_{_dt_tag(dt_ms)}.npz", dt_ms=np.float64(dt_ms), **tr_obj)

    # Verify D1 identical target & gain trajectories across all dt levels
    ref_dt = DEFAULT_DT_MS[-1]
    d1_qref_max_diff = max(
        float(np.max(np.abs(d1_traces_by_dt[dt]["q_ref_isaac"] - d1_traces_by_dt[ref_dt]["q_ref_isaac"])))
        for dt in DEFAULT_DT_MS
    )
    d1_kp_max_diff = max(
        float(np.max(np.abs(d1_traces_by_dt[dt]["kp_lower"] - d1_traces_by_dt[ref_dt]["kp_lower"])))
        for dt in DEFAULT_DT_MS
    )
    d1_kd_max_diff = max(
        float(np.max(np.abs(d1_traces_by_dt[dt]["kd_lower"] - d1_traces_by_dt[ref_dt]["kd_lower"])))
        for dt in DEFAULT_DT_MS
    )

    # First-20ms co-trajectory check: D0 vs D1 vs D2 at each dt
    co_traj_20ms = []
    for dt_ms in DEFAULT_DT_MS:
        decim = int(round(0.020 / (dt_ms * 1e-3)))
        p0 = d0_traces_by_dt[dt_ms]["foot_link_pos_w"]
        p1 = d1_traces_by_dt[dt_ms]["foot_link_pos_w"][:decim]
        p2 = d2_traces_by_dt[dt_ms]["foot_link_pos_w"][:decim]
        co_traj_20ms.append(
            {
                "dt_ms": dt_ms,
                "d0_vs_d1_max_foot_diff_m": float(np.max(np.abs(p0 - p1))),
                "d0_vs_d2_max_foot_diff_m": float(np.max(np.abs(p0 - p2))),
                "d1_first_20ms_max_mud_F_N": float(np.max(np.abs(d1_traces_by_dt[dt_ms]["F_mud_z_total_N"][:decim]))),
                "d2_first_20ms_max_mud_F_N": float(np.max(np.abs(d2_traces_by_dt[dt_ms]["F_mud_z_total_N"][:decim]))),
            }
        )

    d1_gates = evaluate_d_m3_gates(d1_metrics)
    d2_gates = evaluate_d_m3_gates(d2_metrics)

    # Write CSVs and strict JSON
    _write_csv(out_dir / "d0_summary.csv", d0_summaries)
    metrics_rows = []
    for m in d1_metrics + d2_metrics:
        d = m.to_dict()
        d["anomaly_flags"] = ";".join(d["anomaly_flags"])
        metrics_rows.append(d)
    _write_csv(out_dir / "d1_d2_metrics.csv", metrics_rows)

    gate_rows = []
    for g in d1_gates + d2_gates:
        vh = g["vs_half"] or {}
        vq = g["vs_quarter"] or {}
        gate_rows.append(
            {
                "mode": g["mode"],
                "dt_ms": g["dt_ms"],
                "candidate_valid": g["candidate_valid"],
                "has_both_refs": g["has_both_refs"],
                "pass_4gates_both_refs": g["pass_4gates_both_refs"],
                "pass_5gates_both_refs": g["pass_5gates_both_refs"],
                "h2_ref_dt_ms": vh.get("ref_dt_ms"),
                "h2_sink_diff_mm": vh.get("max_sinkage_diff_mm"),
                "h2_net_imp_rel_diff": vh.get("net_impulse_rel_diff"),
                "h2_peak_rel_diff": vh.get("peak_force_rel_diff"),
                "h2_pelvis_z_diff_mm": vh.get("final_pelvis_z_diff_mm"),
                "h2_cand_std_N": vh.get("cand_last_0p2s_F_std_N"),
                "h2_std_diag_pass": vh.get("std_diag_pass_40N"),
                "h2_end_link_diff_mm": vh.get("end_0p4s_link_height_diff_mm"),
                "h2_end_orient_diff_mm": vh.get("end_0p4s_orient_diff_mm"),
                "h2_end_depth_diff_mm": vh.get("end_0p4s_same_time_depth_diff_mm"),
                "h4_ref_dt_ms": vq.get("ref_dt_ms"),
                "h4_sink_diff_mm": vq.get("max_sinkage_diff_mm"),
                "h4_net_imp_rel_diff": vq.get("net_impulse_rel_diff"),
                "h4_peak_rel_diff": vq.get("peak_force_rel_diff"),
                "h4_pelvis_z_diff_mm": vq.get("final_pelvis_z_diff_mm"),
                "h4_cand_std_N": vq.get("cand_last_0p2s_F_std_N"),
                "h4_std_diag_pass": vq.get("std_diag_pass_40N"),
                "h4_end_link_diff_mm": vq.get("end_0p4s_link_height_diff_mm"),
                "h4_end_orient_diff_mm": vq.get("end_0p4s_orient_diff_mm"),
                "h4_end_depth_diff_mm": vq.get("end_0p4s_same_time_depth_diff_mm"),
            }
        )
    _write_csv(out_dir / "d1_d2_gates.csv", gate_rows)

    summary_json = sanitize_json_value(
        {
            "model_audit": model_audit,
            "policy_replay_parity_20steps": policy_parity,
            "m3_gates": D_M3_GATES,
            "d1_target_gain_invariance": {
                "max_q_ref_diff": d1_qref_max_diff,
                "max_kp_diff": d1_kp_max_diff,
                "max_kd_diff": d1_kd_max_diff,
            },
            "first_20ms_co_trajectory": co_traj_20ms,
            "d0": d0_summaries,
            "d1": {"metrics": [m.to_dict() for m in d1_metrics], "gates": d1_gates},
            "d2": {"metrics": [m.to_dict() for m in d2_metrics], "gates": d2_gates},
        }
    )
    with (out_dir / "m35_d_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary_json, fp, indent=2, allow_nan=False)

    print(f"Saved M3.5 Phase D results to {out_dir}")
    print(f"  Policy 20-step replay max err: {policy_parity['max_abs_action_err']:.3e} (pass<1e-4={policy_parity['pass_1e4_threshold']})")
    print(f"  D1 target/gain invariance diffs: qref={d1_qref_max_diff:.1e}, kp={d1_kp_max_diff:.1e}, kd={d1_kd_max_diff:.1e}")
    for label, gs in (("D1_fixed_action_mud", d1_gates), ("D2_closed_loop_mud", d2_gates)):
        p4 = [g["dt_ms"] for g in gs if g["pass_4gates_both_refs"]]
        p5 = [g["dt_ms"] for g in gs if g["pass_5gates_both_refs"]]
        print(f"  {label:20s} | pass_4gates={p4} | pass_5gates(with_std)={p5}")


if __name__ == "__main__":
    main()
