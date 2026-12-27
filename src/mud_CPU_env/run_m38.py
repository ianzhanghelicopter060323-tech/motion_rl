"""M3.8 CLI entry point for Parts A through F."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M3.8 experiments (Parts A-F)")
    parser.add_argument("--parts", nargs="+", default=["A"], help="Parts to run: A, B, C, D, E, F, PLOTS, or ALL")
    parser.add_argument("--out-dir", type=str, default="runs/g1_mud/m38_ef62ad/r01", help="Output directory")
    parser.add_argument("--device", type=str, default="auto", help="Device for Part F: auto, cpu, or cuda")
    parser.add_argument("--no-a1-0p078125", action="store_true", help="Skip 0.078125 ms in Part A1 if 0.15625 is reliable")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    parts = [p.upper() for p in args.parts]
    if "ALL" in parts:
        parts = ["A", "B", "C", "D", "E", "F", "PLOTS"]

    if "A" in parts:
        from mud_CPU_env.m38_part_a import run_part_a1_h1_reference, run_part_a2_g_24_events

        out_a = out_root / "part_a"
        r2 = run_part_a2_g_24_events(out_a)
        print(f"[M3.8 A2] Completed {r2['total_rows']} G rows. EX ref reliable={r2['ex_ref_check']['reliable']}", flush=True)
        r1 = run_part_a1_h1_reference(out_a, run_0p078125=(not args.no_a1_0p078125))
        print(f"[M3.8 A1] Completed H1 reference. EX ref reliable={r1['ex_reliability_final']['reliable']}", flush=True)

    if "B" in parts:
        from mud_CPU_env.m38_part_b import run_part_b_all

        out_b = out_root / "part_b"
        rb = run_part_b_all(out_b)
        print(f"[M3.8 B] Completed Part B ({len(rb.get('cases', {}))} cases)", flush=True)

    if "C" in parts:
        from mud_CPU_env.m38_part_c import run_part_c_all

        out_c = out_root / "part_c"
        rc = run_part_c_all(out_c)
        print(f"[M3.8 C] Completed Part C ({rc.get('n_cases')} test states)", flush=True)

    if "D" in parts:
        from mud_CPU_env.m38_part_d import run_part_d_all

        out_d = out_root / "part_d"
        rd = run_part_d_all(out_d)
        print(f"[M3.8 D] Completed Part D", flush=True)

    if "E" in parts or "F" in parts or "CUDA_CHECK" in parts:
        from mud_CPU_env.m38_part_e_f import (
            run_part_e_cpu_accuracy,
            run_part_f_benchmarks,
            run_part_f_cuda_accuracy_and_isolation,
        )

        out_ef = out_root / "part_ef"
        if "E" in parts:
            re = run_part_e_cpu_accuracy(out_ef)
            print(f"[M3.8 E] Completed Part E CPU accuracy ({re.get('n_cases')} cases)", flush=True)
        if "F" in parts:
            rf = run_part_f_benchmarks(out_ef, device_req=args.device)
            print(f"[M3.8 F] Completed Part F benchmarks (device={rf.get('device')})", flush=True)
        if "CUDA_CHECK" in parts:
            rcu = run_part_f_cuda_accuracy_and_isolation(out_ef)
            all_iso = all(v["isolation_passed"] for v in rcu["cuda_anomaly_isolation"].values())
            print(f"[M3.8 CUDA_CHECK] Completed CUDA fp32/fp64 accuracy & isolation (all_iso={all_iso})", flush=True)

    if "PLOTS" in parts:
        from mud_CPU_env.m38_plots import generate_m38_plots

        gen = generate_m38_plots(out_root)
        print(f"[M3.8 PLOTS] Generated {len(gen)} figures", flush=True)


if __name__ == "__main__":
    main()
