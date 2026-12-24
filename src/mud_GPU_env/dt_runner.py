"""M3 Stage 1 CLI & isolated GPU runner for physics-dt sensitivity and convergence verification.

Modes:
  - `--mode analyze`: offline/CPU validation & convergence judgment on existing/new NPZ files.
  - `--mode run`: spawns isolated Isaac Sim subprocesses for requested `--dts` (keeping 20 ms
    control period, 0.40 s duration, 1e-6 m 16-patch just-touching calibration, real G1 USD),
    verifies actual `sim.get_physics_dt()`, records wall-time & joint tracking diagnostics,
    merges optional `--existing-npz`, and runs automatic convergence judgment.

Entrypoint:
    bash script/analyze_g1_mud_dt.sh --mode analyze --npz <file1.npz> <file2.npz> ... --output-dir <dir>
    bash lets_go.sh -- bash script/analyze_g1_mud_dt.sh --mode run \
        --dts 0.00015625 0.000078125 --npz <existing1.npz> ... --output-dir runs/g1_mud/m3_dt_check
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .dt_convergence import evaluate_dt_convergence, render_convergence_markdown
from .wrench_utils import validate_fresh_output_dir

CONTROL_DT_S = 0.020
DURATION_S = 0.40


def _run_single_dt_worker(
    out_dir: Path,
    dt_val: float,
    mode_name: str,
    mud_dtype_str: str,
    device: str,
    headless: bool,
    usd_path: Optional[Path],
    water_content: int,
    solver_pos_iters: Optional[int],
    solver_vel_iters: Optional[int],
) -> Dict[str, Any]:
    """Isolated Isaac Sim worker for a single (dt, mode, mud_dtype) run."""
    import torch
    from isaaclab.app import AppLauncher
    from .isaac_adapter import IsaacG1MudAdapter
    from .params import BatchedMudFootConfig, TABLE_S1_VERTICAL
    from .probe_g1_mud import _build_g1_scene, _reset_g1, _resolve_g1_usd, TOUCH_CLEARANCE_M
    from .probe_rigid import safe_close_sim_and_app

    resolved_usd = _resolve_g1_usd(usd_path)
    app_launcher = AppLauncher(headless=headless, device=device)
    simulation_app = app_launcher.app
    sim: Any = None
    try:
        sim, robot, origins, actual_dt = _build_g1_scene(resolved_usd, num_envs=1, dt=dt_val, device=device)
        if solver_pos_iters is not None:
            robot.root_physx_view.set_solver_position_iteration_counts(
                torch.full((1,), int(solver_pos_iters), dtype=torch.int32, device=robot.device)
            )
        if solver_vel_iters is not None:
            robot.root_physx_view.set_solver_velocity_iteration_counts(
                torch.full((1,), int(solver_vel_iters), dtype=torch.int32, device=robot.device)
            )

        # Calibrate exact 16-patch lowest point + 1e-6 m clearance
        cal = _reset_g1(sim, robot, origins, root_z=0.74, sim_dt=actual_dt)
        root_z_touch = 0.74 - cal["init_min_patch_z_rel_m"] + TOUCH_CLEARANCE_M

        use_06kg = mode_name == "implicit_06kg"
        mud_dtype = torch.float64 if mud_dtype_str == "float64" else torch.float32
        cfg_d = BatchedMudFootConfig(
            params=TABLE_S1_VERTICAL[water_content],
            use_viscous_implicit_06kg=use_06kg,
            tangential_control_enabled=True,
        )
        adapter = IsaacG1MudAdapter(robot, cfg_d, env_origins=origins, enabled=True, dtype=mud_dtype)
        init_state = _reset_g1(sim, robot, origins, root_z=root_z_touch, sim_dt=actual_dt, adapter=adapter)

        pelvis_id = robot.body_names.index("pelvis")
        decimation = int(round(CONTROL_DT_S / actual_dt))
        if abs(decimation * actual_dt - CONTROL_DT_S) > 1e-7:
            raise RuntimeError(f"dt={actual_dt} does not evenly divide control_dt={CONTROL_DT_S}")
        n_ctrl_steps = int(round(DURATION_S / CONTROL_DT_S))

        time_hist: List[float] = []
        fz_hist: List[float] = []
        sink_hist: List[float] = []
        pz_hist: List[float] = []
        max_jerr = 0.0
        t0_wall = time.perf_counter()
        total_substeps = 0

        for _ in range(n_ctrl_steps):
            robot.set_joint_position_target(robot.data.default_joint_pos)
            for _ in range(decimation):
                rec = adapter.step_and_apply(actual_dt)
                robot.write_data_to_sim()
                sim.step(render=False)
                adapter.notify_sim_stepped()
                robot.update(actual_dt)
                total_substeps += 1

                time_hist.append(total_substeps * actual_dt)
                fz_hist.append(float(rec.wrench_out.F_mud_z[0].sum().item()))
                sink_hist.append(float(rec.wrench_out.max_depth_m[0].max().item()))
                pz_hist.append(float((robot.data.body_link_pos_w[0, pelvis_id, 2] - origins[0, 2]).item()))
                jerr = float((robot.data.joint_pos[0] - robot.data.default_joint_pos[0]).abs().max().item())
                if jerr > max_jerr:
                    max_jerr = jerr

        wall_s = time.perf_counter() - t0_wall
        tag = f"{mode_name}_{mud_dtype_str}_dt{actual_dt * 1000.0:g}ms"
        npz_path = out_dir / f"diag_{tag}.npz"
        np.savez_compressed(
            npz_path,
            time_s=np.asarray(time_hist, dtype=np.float64),
            dt_s=np.asarray(actual_dt, dtype=np.float64),
            F_mud_z_total_N=np.asarray(fz_hist, dtype=np.float64),
            max_sinkage_m=np.asarray(sink_hist, dtype=np.float64),
            pelvis_z_rel_m=np.asarray(pz_hist, dtype=np.float64),
            meta_viscous_mode=np.asarray(mode_name),
            meta_mud_dtype=np.asarray(mud_dtype_str),
            meta_water_content_pct=np.asarray(int(water_content), dtype=np.int64),
            meta_solver_pos_iters=np.asarray(-1 if solver_pos_iters is None else int(solver_pos_iters), dtype=np.int64),
            meta_solver_vel_iters=np.asarray(-1 if solver_vel_iters is None else int(solver_vel_iters), dtype=np.int64),
        )
        meta = {
            "tag": tag,
            "mode": mode_name,
            "mud_dtype": mud_dtype_str,
            "requested_dt_s": float(dt_val),
            "actual_physics_dt_s": actual_dt,
            "control_dt_s": CONTROL_DT_S,
            "decimation": decimation,
            "total_substeps": total_substeps,
            "wall_time_s": round(wall_s, 4),
            "ms_per_substep": round(1000.0 * wall_s / max(total_substeps, 1), 4),
            "max_joint_pos_err_rad": round(max_jerr, 6),
            "solver_pos_iters": solver_pos_iters,
            "solver_vel_iters": solver_vel_iters,
            "init_state": init_state,
            "npz_path": str(npz_path),
        }
        meta_path = out_dir / f"meta_{tag}.json"
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return meta
    finally:
        safe_close_sim_and_app(sim, simulation_app)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("analyze", "run"), default="analyze")
    parser.add_argument("--npz", type=Path, nargs="*", default=[], help="Existing NPZ files to analyze/merge.")
    parser.add_argument("--dts", type=float, nargs="*", default=[], help="Physics dt values (s) to run in --mode run.")
    parser.add_argument("--viscous-mode", choices=("raw_d4a", "implicit_06kg"), default="raw_d4a")
    parser.add_argument("--mud-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--water-content", type=int, default=25, choices=(25, 35, 45))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--usd-path", type=Path, default=None)
    parser.add_argument("--solver-pos-iters", type=int, default=None)
    parser.add_argument("--solver-vel-iters", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-overwrite", action="store_true")
    parser.add_argument("--require-converged", action="store_true", help="Exit 1 if no candidate meets convergence gates.")
    parser.add_argument("--gui", dest="headless", action="store_false")
    parser.add_argument("--worker-dt", type=float, default=None, help=argparse.SUPPRESS)
    parser.set_defaults(headless=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.worker_dt is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _run_single_dt_worker(
            out_dir=args.output_dir,
            dt_val=args.worker_dt,
            mode_name=args.viscous_mode,
            mud_dtype_str=args.mud_dtype,
            device=args.device,
            headless=args.headless,
            usd_path=args.usd_path,
            water_content=args.water_content,
            solver_pos_iters=args.solver_pos_iters,
            solver_vel_iters=args.solver_vel_iters,
        )
        return 0

    out_dir = validate_fresh_output_dir(args.output_dir, allow_overwrite=args.allow_overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_npz: List[Path] = [p.expanduser().resolve() for p in args.npz]
    worker_metas: List[Dict[str, Any]] = []

    if args.mode == "run":
        if not args.dts:
            raise ValueError("--mode run requires at least one value in --dts")
        sub_dir = out_dir / "runs"
        sub_dir.mkdir(parents=True, exist_ok=True)
        for dt_val in args.dts:
            tag = f"{args.viscous_mode}_{args.mud_dtype}_dt{dt_val * 1000.0:g}ms"
            expected_npz = sub_dir / f"diag_{tag}.npz"
            expected_meta = sub_dir / f"meta_{tag}.json"
            for stale in (expected_npz, expected_meta):
                if stale.exists():
                    stale.unlink()
            cmd = [
                sys.executable, "-u", "-m", "mud_GPU_env.dt_runner",
                "--mode", "run",
                "--worker-dt", f"{dt_val:.10g}",
                "--viscous-mode", args.viscous_mode,
                "--mud-dtype", args.mud_dtype,
                "--water-content", str(args.water_content),
                "--device", args.device,
                "--output-dir", str(sub_dir),
                "--allow-overwrite",
            ]
            if args.usd_path is not None:
                cmd.extend(["--usd-path", str(args.usd_path)])
            if args.solver_pos_iters is not None:
                cmd.extend(["--solver-pos-iters", str(args.solver_pos_iters)])
            if args.solver_vel_iters is not None:
                cmd.extend(["--solver-vel-iters", str(args.solver_vel_iters)])
            if not args.headless:
                cmd.append("--gui")
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0 or not expected_npz.is_file() or not expected_meta.is_file():
                raise RuntimeError(
                    f"dt worker failed for dt={dt_val} (rc={proc.returncode}, npz={expected_npz.is_file()})"
                )
            worker_metas.append(json.loads(expected_meta.read_text(encoding="utf-8")))
            all_npz.append(expected_npz)

    if not all_npz:
        raise ValueError("No NPZ files provided or generated for convergence analysis")

    report = evaluate_dt_convergence(all_npz, expected_duration_s=DURATION_S)
    if worker_metas:
        report["worker_runs"] = worker_metas
    md = render_convergence_markdown(report)
    print(md, flush=True)

    out_json = out_dir / "dt_convergence_report.json"
    out_md = out_dir / "dt_convergence_report.md"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_md.write_text(md, encoding="utf-8")
    print(f"[M3-dt] Saved JSON -> {out_json}", flush=True)
    print(f"[M3-dt] Saved MD   -> {out_md}", flush=True)

    if args.require_converged and not report["overall_converged"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
