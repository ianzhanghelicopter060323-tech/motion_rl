"""CLI runner for M3.6 A-F whole-body semi-implicit linear viscous solver verification.

Usage:
    PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
        /home/ian/.cache/m35-ace25f/bin/python -m mud_CPU_env.run_m36 \
        --output-dir runs/g1_mud/m36_d4e62b/agy_r1

Returns exit code 0 iff all A-F verification gates pass; non-zero otherwise.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

from mud_CPU_env.m36_experiments import (
    run_m36_exp_a,
    run_m36_exp_b,
    run_m36_exp_c_and_d,
    run_m36_exp_e_and_f,
)
from mud_CPU_env.metrics import DEFAULT_DT_MS, sanitize_json_value


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run M3.6 A-F whole-body semi-implicit solver verification.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/g1_mud/m36_d4e62b/agy_r1"))
    args = parser.parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_a = run_m36_exp_a()
    exp_b = run_m36_exp_b(DEFAULT_DT_MS)
    exp_c, exp_d = run_m36_exp_c_and_d()
    exp_e, exp_f = run_m36_exp_e_and_f(DEFAULT_DT_MS)

    _write_csv(out_dir / "exp_a_analytic.csv", exp_a["rows"])
    _write_csv(out_dir / "exp_b_m35c_parity.csv", exp_b["rows"])
    _write_csv(out_dir / "exp_c_g1_extract.csv", exp_c["rows"])
    _write_csv(out_dir / "exp_d_jacobian_com.csv", exp_d["rows"])
    _write_csv(out_dir / "exp_e_contact_patterns.csv", exp_e["rows"])
    _write_csv(out_dir / "exp_f_closure_energy.csv", exp_f["rows"])

    all_pass = bool(exp_a["pass"] and exp_b["pass"] and exp_c["pass"] and exp_d["pass"] and exp_e["pass"] and exp_f["pass"])

    summary = sanitize_json_value(
        {
            "overall_pass": all_pass,
            "dt_ms_grid": list(DEFAULT_DT_MS),
            "exp_a": exp_a,
            "exp_b": exp_b,
            "exp_c": exp_c,
            "exp_d": exp_d,
            "exp_e": exp_e,
            "exp_f": exp_f,
        }
    )
    with (out_dir / "m36_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, allow_nan=False)

    print(f"Saved M3.6 A-F results to {out_dir}")
    print(f"  A (analytic BE):       pass={exp_a['pass']} | max_be_err={exp_a['max_be_abs_err']:.3e} | max_lin_res={exp_a['max_norm_lin_res']:.3e}")
    print(f"  B (M3.5 C parity):     pass={exp_b['pass']} | max_v1_diff={exp_b['max_v1_diff']:.3e} | max_F_diff={exp_b['max_F_applied_diff_N']:.3e}")
    print(f"  C (G1 43x43 / 16x43):  pass={exp_c['pass']} | n_configs={exp_c['n_configs']}")
    print(f"  D (FD / vel / COM):    pass={exp_d['pass']} | max_fd={exp_d['max_fd_err']:.3e} | max_vel={exp_d['max_vel_err_mps']:.3e} | max_com={exp_d['max_com_map_err']:.3e}")
    print(
        f"  E (5 contact + cross): pass={exp_e['pass']} | max_ref_diff={exp_e['max_ref_v1_diff']:.3e} | "
        f"L->R_5ms={exp_e['left_only_5ms_right_foot_dvz_mps']} | R->L_5ms={exp_e['right_only_5ms_left_foot_dvz_mps']}"
    )
    print(f"  F (closure & invalid): pass={exp_f['pass']} | max_mom={exp_f['max_mom_res_load']:.3e} | max_vw={exp_f['max_virtual_work_err']:.3e} | max_lin_res={exp_f['max_norm_lin_res']:.3e}")
    print(f"  OVERALL PASS: {all_pass}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
