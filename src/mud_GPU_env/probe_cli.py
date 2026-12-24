"""Unified CLI for M2 Isaac Lab physics probes (`script/probe_g1_mud.sh`).

Important: Omniverse Kit's `SimulationApp.close()` can terminate the worker process with
exit code 0 even when checks report `passed=False`. Therefore, the user-facing parent
process for `--stage a`, `--stage b`, and `--stage all` NEVER imports Isaac Sim directly;
instead it spawns isolated worker subprocesses, removes any stale target JSON before launch,
and determines the final exit code from BOTH worker returncode AND the freshly written JSON.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .wrench_utils import validate_fresh_output_dir


def verify_fresh_stage_report(
    report_path: Path,
    child_rc: int,
    pass_key: Optional[str] = "passed",
    required_keys: Sequence[str] = (),
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """Verify worker returncode and freshly produced JSON report."""
    if child_rc != 0:
        return False, f"Worker exited with non-zero rc={child_rc}", None
    if not report_path.is_file():
        return False, f"Expected fresh report JSON missing after worker exit: {report_path}", None
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Malformed report JSON {report_path}: {type(exc).__name__}: {exc}", None
    if not isinstance(payload, dict):
        return False, f"Report JSON root is not an object: {report_path}", None
    for k in required_keys:
        if k not in payload:
            return False, f"Report JSON missing required key {k!r}: {report_path}", payload
    if pass_key is not None and payload.get(pass_key) is not True:
        return False, f"Report JSON {report_path} has {pass_key}={payload.get(pass_key)!r} (expected True)", payload
    return True, "OK", payload


def _remove_stale_file(path: Path) -> None:
    if path.exists():
        path.unlink()


def _run_stage_a_parent(args: argparse.Namespace) -> int:
    out_dir = validate_fresh_output_dir(args.output_dir, allow_overwrite=args.allow_overwrite)
    report_path = out_dir / "probe_a_rigid.json"
    _remove_stale_file(report_path)

    cmd: List[str] = [
        sys.executable, "-u", "-m", "mud_GPU_env.probe_cli",
        "--stage", "a",
        "--a-worker",
        "--output-dir", str(out_dir),
        "--device", args.device,
        "--dt", f"{args.dt:g}",
    ]
    if args.allow_overwrite:
        cmd.append("--allow-overwrite")
    if not args.headless:
        cmd.append("--gui")

    proc = subprocess.run(cmd, check=False)
    ok, reason, _ = verify_fresh_stage_report(report_path, proc.returncode, pass_key="passed")
    if not ok:
        print(f"[M2-A parent] FAIL: {reason}", file=sys.stderr, flush=True)
        return 1
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("a", "b", "c", "all"),
        default="a",
        help="M2 probe stage to execute: a (groundless rigid wrench probe), b (G1 adapter), c (contact/reset), all.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Fresh output directory for machine-readable JSON reports and logs.",
    )
    parser.add_argument("--device", default="cuda:0", help="Simulation device (default cuda:0).")
    parser.add_argument("--dt", type=float, default=0.005, help="Physics substep dt in seconds (default 0.005).")
    parser.add_argument("--usd-path", type=Path, default=None, help="Optional explicit G1 USD path (defaults to MOTION_RL_G1_USD).")
    parser.add_argument("--water-content", type=int, default=25, choices=(25, 35, 45), help="Mud water content pct (default 25).")
    parser.add_argument("--gui", dest="headless", action="store_false", help="Run with GUI (default headless).")
    parser.add_argument("--allow-overwrite", action="store_true", help="Allow writing into non-empty output-dir.")
    # Internal isolated-worker flags
    parser.add_argument("--a-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--b-subtask", choices=("interface", "diag"), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--subtask-out", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--root-z-touch", type=float, default=0.74, help=argparse.SUPPRESS)
    parser.set_defaults(headless=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.stage == "a":
        if args.a_worker:
            from .probe_rigid import run_probe_a

            rep = run_probe_a(
                output_dir=args.output_dir,
                device=args.device,
                headless=args.headless,
                dt=args.dt,
                allow_overwrite=args.allow_overwrite,
            )
            return 0 if rep["passed"] else 1
        return _run_stage_a_parent(args)

    if args.stage == "b":
        from .probe_g1_mud import (
            run_probe_b,
            run_probe_b_diag_subtask,
            run_probe_b_interface_subtask,
        )

        if args.b_subtask == "interface":
            assert args.subtask_out is not None
            rep = run_probe_b_interface_subtask(
                out_json=args.subtask_out,
                device=args.device,
                headless=args.headless,
                usd_path=args.usd_path,
                water_content=args.water_content,
            )
            return 0 if rep["interface_passed"] else 1
        if args.b_subtask == "diag":
            assert args.subtask_out is not None
            run_probe_b_diag_subtask(
                out_json=args.subtask_out,
                dt_val=args.dt,
                root_z_touch=args.root_z_touch,
                device=args.device,
                headless=args.headless,
                usd_path=args.usd_path,
                water_content=args.water_content,
            )
            return 0

        rep = run_probe_b(
            output_dir=args.output_dir,
            device=args.device,
            headless=args.headless,
            usd_path=args.usd_path,
            water_content=args.water_content,
            allow_overwrite=args.allow_overwrite,
        )
        return 0 if rep["passed"] else 1

    if args.stage == "c":
        from .probe_contact import run_probe_c

        rep = run_probe_c(
            output_dir=args.output_dir,
            device=args.device,
            dt=args.dt,
            water_content=args.water_content,
            allow_overwrite=args.allow_overwrite,
        )
        return 0 if rep["passed"] else 1

    if args.stage == "all":
        base = validate_fresh_output_dir(args.output_dir, allow_overwrite=args.allow_overwrite)
        base.mkdir(parents=True, exist_ok=True)
        stage_reports = (
            ("a", base / "stage_a", "probe_a_rigid.json"),
            ("b", base / "stage_b", "probe_b_g1_adapter.json"),
            ("c", base / "stage_c", "probe_c_contact_reset.json"),
        )
        all_ok = True
        for sub_stage, sub_dir, json_name in stage_reports:
            target_json = sub_dir / json_name
            _remove_stale_file(target_json)
            cmd = [
                sys.executable, "-u", "-m", "mud_GPU_env.probe_cli",
                "--stage", sub_stage,
                "--output-dir", str(sub_dir),
                "--device", args.device,
                "--dt", f"{args.dt:g}",
                "--water-content", str(args.water_content),
                "--allow-overwrite",
            ]
            if args.usd_path is not None:
                cmd.extend(["--usd-path", str(args.usd_path)])
            if not args.headless:
                cmd.append("--gui")
            proc = subprocess.run(cmd, check=False)
            ok, reason, _ = verify_fresh_stage_report(target_json, proc.returncode, pass_key="passed")
            if not ok:
                print(f"[M2-ALL parent] stage {sub_stage} FAIL: {reason}", file=sys.stderr, flush=True)
                all_ok = False
        return 0 if all_ok else 1

    raise ValueError(f"Unsupported stage: {args.stage!r}")


if __name__ == "__main__":
    sys.exit(main())
