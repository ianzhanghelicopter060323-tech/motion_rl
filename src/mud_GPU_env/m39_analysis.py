"""M3.9 Offline Post-Analysis: F 2.0s Pre-Fall vs Post-Fall Split & Isaac Closed-Loop Gate Evaluator."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from mud_CPU_env.metrics import sanitize_json_value


def analyze_f_2s_prefall_split(f_dir: Path) -> Dict[str, Any]:
    """Split the 8 saved F_closed_loop_2s NPZ traces into per-run pre-fall, common pre-fall, and post-fall."""
    specs = [
        ("EX", 0.625, "dt_0p625ms.npz"),
        ("EX", 0.3125, "dt_0p3125ms.npz"),
        ("EX", 0.15625, "dt_0p15625ms.npz"),
        ("EX", 0.078125, "dt_0p078125ms.npz"),
        ("EX", 0.0390625, "dt_0p0390625ms.npz"),
        ("WB_ADAPT", 1.25, "dt_1p25ms.npz"),
        ("WB_ADAPT", 0.625, "dt_0p625ms.npz"),
        ("WB_ADAPT", 0.3125, "dt_0p3125ms.npz"),
    ]
    traces: Dict[str, Dict[str, np.ndarray]] = {}
    fall_times: Dict[str, float] = {}
    for method, dt_ms, fname in specs:
        p = f_dir / "traces" / "F_closed_loop_2s" / method / fname
        with np.load(p, allow_pickle=False) as npz:
            tr = {k: np.asarray(npz[k]) for k in npz.files}
        key = f"{method}_{dt_ms}"
        traces[key] = tr
        pz = tr["root_pos_w"][:, 2]
        t = tr["t_start_s"]
        f_idx = np.where(pz < 0.35)[0]
        fall_times[key] = float(t[f_idx[0]]) if len(f_idx) > 0 else float(t[-1])

    # Common pre-fall window across ALL 8 runs (strictly before earliest fall) and across converged 7 runs (excl EX 0.625)
    common_all8_s = min(fall_times.values())
    common_7_s = min(v for k, v in fall_times.items() if k != "EX_0.625")

    rows: List[Dict[str, Any]] = []
    for method, dt_ms, _ in specs:
        key = f"{method}_{dt_ms}"
        tr = traces[key]
        t = np.asarray(tr["t_start_s"], dtype=np.float64)
        dt_arr = np.asarray(tr["dt_s"], dtype=np.float64) if "dt_s" in tr else np.full(len(t), dt_ms * 1e-3)
        fz = np.asarray(tr["F_mud_z_total_N"], dtype=np.float64)
        sink_mm = np.max(np.asarray(tr["foot_max_sinkage_m"], dtype=np.float64), axis=1) * 1000.0
        pz = np.asarray(tr["root_pos_w"][:, 2], dtype=np.float64)
        ft = fall_times[key]

        m_pre = t < ft
        m_post = t >= ft
        m_c7 = t < common_7_s
        m_04 = t < 0.40

        def _win_stats(mask: np.ndarray) -> Dict[str, float]:
            if not np.any(mask):
                return {"peak_N": float("nan"), "peak_t_s": float("nan"), "sink_mm": float("nan"), "net_imp_Ns": float("nan"), "end_pz_m": float("nan")}
            idx_pk = int(np.argmax(fz[mask]))
            t_m = t[mask]
            return {
                "peak_N": float(np.max(fz[mask])),
                "peak_t_s": float(t_m[idx_pk]),
                "sink_mm": float(np.max(sink_mm[mask])),
                "net_imp_Ns": float(np.sum(fz[mask] * dt_arr[mask])),
                "end_pz_m": float(pz[mask][-1]),
            }

        s_full = _win_stats(np.ones(len(t), dtype=bool))
        s_pre = _win_stats(m_pre)
        s_post = _win_stats(m_post)
        s_c7 = _win_stats(m_c7)
        s_04 = _win_stats(m_04)
        rows.append(
            {
                "method": method,
                "dt_ms": dt_ms,
                "fall_time_s": ft,
                "global_peak_N": s_full["peak_N"],
                "global_peak_time_s": s_full["peak_t_s"],
                "peak_is_after_fall": bool(s_full["peak_t_s"] >= ft),
                "prefall_peak_N": s_pre["peak_N"],
                "prefall_peak_time_s": s_pre["peak_t_s"],
                "prefall_max_sink_mm": s_pre["sink_mm"],
                "prefall_net_imp_Ns": s_pre["net_imp_Ns"],
                "postfall_peak_N": s_post["peak_N"],
                "postfall_max_sink_mm": s_post["sink_mm"],
                "common_1p89s_peak_N": s_c7["peak_N"],
                "common_1p89s_sink_mm": s_c7["sink_mm"],
                "common_1p89s_net_imp_Ns": s_c7["net_imp_Ns"],
                "common_1p89s_end_pz_m": s_c7["end_pz_m"],
                "win_0p40s_peak_N": s_04["peak_N"],
                "win_0p40s_sink_mm": s_04["sink_mm"],
                "win_0p40s_net_imp_Ns": s_04["net_imp_Ns"],
                "win_0p40s_end_pz_m": s_04["end_pz_m"],
            }
        )

    # Compute errors vs EX 0.0390625 on common_1p89s pre-fall window
    ref = next(r for r in rows if r["method"] == "EX" and abs(r["dt_ms"] - 0.0390625) < 1e-9)
    for r in rows:
        r["c7_vs_ex_peak_rel"] = abs(r["common_1p89s_peak_N"] - ref["common_1p89s_peak_N"]) / max(abs(ref["common_1p89s_peak_N"]), 1e-9)
        r["c7_vs_ex_sink_diff_mm"] = abs(r["common_1p89s_sink_mm"] - ref["common_1p89s_sink_mm"])
        r["c7_vs_ex_imp_rel"] = abs(r["common_1p89s_net_imp_Ns"] - ref["common_1p89s_net_imp_Ns"]) / max(abs(ref["common_1p89s_net_imp_Ns"]), 1e-9)
        r["c7_vs_ex_pz_diff_mm"] = abs(r["common_1p89s_end_pz_m"] - ref["common_1p89s_end_pz_m"]) * 1000.0

    csv_path = f_dir / "f_closed_loop_2s_prefall_split.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    res = sanitize_json_value(
        {
            "common_all8_prefall_s": common_all8_s,
            "common_7_prefall_s": common_7_s,
            "rows": rows,
            "csv_path": str(csv_path),
        }
    )
    (f_dir / "f_closed_loop_2s_prefall_split.json").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="M3.9 F 2.0s pre-fall/post-fall split analysis.")
    parser.add_argument("--f-dir", type=Path, required=True)
    args = parser.parse_args()
    res = analyze_f_2s_prefall_split(args.f_dir)
    print(f"Common pre-fall window (all 8): {res['common_all8_prefall_s']:.4f} s; (excl EX 0.625): {res['common_7_prefall_s']:.4f} s")
    for r in res["rows"]:
        print(
            f"  {r['method']:8s} {r['dt_ms']:9.7g}ms | fall={r['fall_time_s']:.4f}s | "
            f"pre_pk={r['common_1p89s_peak_N']:7.1f}N ({r['c7_vs_ex_peak_rel']*100:5.2f}%) "
            f"pre_sink={r['common_1p89s_sink_mm']:6.2f}mm ({r['c7_vs_ex_sink_diff_mm']:5.2f}mm) "
            f"pre_imp={r['common_1p89s_net_imp_Ns']:6.2f}Ns ({r['c7_vs_ex_imp_rel']*100:4.2f}%) "
            f"pre_pz_diff={r['c7_vs_ex_pz_diff_mm']:5.2f}mm | post_pk={r['postfall_peak_N']:7.1f}N"
        )


if __name__ == "__main__":
    main()
