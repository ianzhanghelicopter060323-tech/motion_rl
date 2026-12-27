"""M3.9 Part 2C: RTX 4090 Benchmark for M3.8 Batched Tensor Solvers (Precision, Isolation, Throughput).

Directly imports and runs M3.8 Part E/F batched tensor solvers (`43D Direct`, `16D Woodbury`,
`6D Foot Rigid-Body`) on the 4090 GPU without modifying any M3.8 code.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any, Dict

import torch

from mud_CPU_env.m38_part_e_f import (
    run_part_f_benchmarks,
    run_part_f_cuda_accuracy_and_isolation,
)
from mud_CPU_env.metrics import sanitize_json_value


def run_4090_tensor_benchmark(
    out_dir: Path,
    ref_pt_path: Path,
    batch_sizes: tuple[int, ...] = (1, 16, 64, 256, 512, 1024, 2048, 4096),
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; 4090 tensor benchmark requires a CUDA GPU.")

    gpu_info = {
        "device_name": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 3),
    }
    print(f"[M3.9 4090 Tensor] GPU: {gpu_info}", flush=True)

    # 1. CUDA fp32 & fp64 precision vs CPU fp64 + single-env anomaly isolation
    print("[M3.9 4090 Tensor] Running CUDA fp32/fp64 precision & anomaly isolation check...", flush=True)
    cuda_chk = run_part_f_cuda_accuracy_and_isolation(out_dir, ref_pt_path=ref_pt_path)

    # 2. CUDA throughput & VRAM benchmark across batch sizes
    print(f"[M3.9 4090 Tensor] Running CUDA throughput benchmark for B={batch_sizes}...", flush=True)
    # Note: m38_part_e_f.run_part_f_benchmarks loads `out_dir/part_ef_base16_template.pt`
    # Wait: in m38_part_e_f.py line 641, run_part_f_benchmarks has a stray `batch64` reference? Let's call our clean wrapper if needed!
    # We run a clean self-contained timing loop using the exact M3.8 solvers + _time_fn_cuda!
    from mud_CPU_env.m38_part_e_f import (
        _time_fn_cuda,
        batched_solve_direct_43,
        batched_solve_foot6d_rigid,
        batched_solve_woodbury_16,
    )
    import csv

    tpl_path = out_dir / "part_ef_base16_template.pt"
    base_16 = torch.load(tpl_path, map_location="cpu", weights_only=False)
    h = float(base_16["h"])

    rows = []
    for dtype_name, dt in (("float32", torch.float32), ("float64", torch.float64)):
        for B in batch_sizes:
            rep = (B + 15) // 16
            A0_cpu = base_16["A0"].repeat(rep, 1, 1)[:B].to(dt).contiguous()
            Jz_cpu = base_16["J_z"].repeat(rep, 1, 1)[:B].to(dt).contiguous()
            E2_cpu = base_16["E_2"].repeat(rep, 1, 1, 1)[:B].to(dt).contiguous()
            J6_cpu = base_16["J_6"].repeat(rep, 1, 1)[:B].to(dt).contiguous()
            c_cpu = base_16["c"].repeat(rep, 1)[:B].to(dt).contiguous()
            vf_cpu = base_16["v_free"].repeat(rep, 1)[:B].to(dt).contiguous()

            A0_d = A0_cpu.to("cuda")
            Jz_d = Jz_cpu.to("cuda")
            E2_d = E2_cpu.to("cuda")
            J6_d = J6_cpu.to("cuda")
            c_d = c_cpu.to("cuda")
            vf_d = vf_cpu.to("cuda")

            D_d = torch.bmm(Jz_d.transpose(-1, -2) * (h * c_d).unsqueeze(1), Jz_d)
            A_fixed = 0.5 * ((A0_d + D_d) + (A0_d + D_d).transpose(-1, -2))
            rhs_fixed = torch.bmm(A0_d, vf_d.unsqueeze(-1))

            bench_specs = [
                ("direct43_kernel_only", lambda: torch.cholesky_solve(rhs_fixed, torch.linalg.cholesky_ex(A_fixed, check_errors=False)[0])),
                ("direct43_assemble_solve", lambda: batched_solve_direct_43(A0_d, Jz_d, c_d, h, vf_d, compute_residual=False)),
                ("woodbury16_assemble_solve", lambda: batched_solve_woodbury_16(A0_d, Jz_d, c_d, h, vf_d, compute_residual=False)),
                ("foot6d_assemble_solve", lambda: batched_solve_foot6d_rigid(A0_d, E2_d, J6_d, c_d, h, vf_d, compute_residual=False)),
            ]
            for bname, bfn in bench_specs:
                med_ms, p95_ms, peak_mb = _time_fn_cuda(bfn)
                rows.append(
                    {
                        "device": "cuda",
                        "dtype": dtype_name,
                        "batch_size": B,
                        "benchmark": bname,
                        "median_ms": med_ms,
                        "p95_ms": p95_ms,
                        "per_env_us": (med_ms * 1e3) / B,
                        "env_steps_per_s": float(B / max(med_ms * 1e-3, 1e-12)),
                        "peak_vram_mb": peak_mb,
                    }
                )
            print(
                f"  -> {dtype_name} B={B:4d}: "
                + ", ".join(f"{r['benchmark']}={r['median_ms']:.3f}ms" for r in rows[-4:]),
                flush=True,
            )

    csv_path = out_dir / "tensor_4090_throughput.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    res = sanitize_json_value(
        {
            "gpu_info": gpu_info,
            "cuda_precision_and_isolation": cuda_chk,
            "throughput_rows": rows,
            "csv_path": str(csv_path),
        }
    )
    (out_dir / "tensor_4090_summary.json").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[M3.9 4090 Tensor] Done! Saved to {out_dir / 'tensor_4090_summary.json'}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="M3.9 RTX 4090 M3.8 Tensor Solver Precision & Throughput Benchmark.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ref-pt", type=Path, required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 16, 64, 256, 512, 1024, 2048, 4096])
    args = parser.parse_args()
    run_4090_tensor_benchmark(args.out_dir, ref_pt_path=args.ref_pt, batch_sizes=tuple(args.batch_sizes))


if __name__ == "__main__":
    main()
