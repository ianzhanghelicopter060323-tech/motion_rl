"""Standalone offline paired verification CLI for M3 Stage 2 rigid vs mud runs.

Usage:
    python -m mud_GPU_env.compare_eval_runs \
        --rigid-dir runs/g1_mud/m3_rigid_20s \
        --mud-dir runs/g1_mud/m3_mud_20s \
        --output runs/g1_mud/m3_paired_20s_compare.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .closed_loop_core import compare_rigid_and_mud_runs


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rigid-dir", type=Path, required=True, help="Directory containing rigid eval_rigid.json & NPZ files.")
    parser.add_argument("--mud-dir", type=Path, required=True, help="Directory containing mud eval_mud.json & NPZ files.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path for paired comparison report.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    rigid_dir = args.rigid_dir.expanduser().resolve()
    mud_dir = args.mud_dir.expanduser().resolve()
    out_path = args.output.expanduser().resolve()

    paired = compare_rigid_and_mud_runs(rigid_dir, mud_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(paired, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ok = bool(paired.get("ok", False))
    print(f"[M3-compare] Saved -> {out_path} (ok={ok})", flush=True)
    if not ok:
        if paired.get("rigid_errors"):
            print(f"[M3-compare] rigid_errors: {paired['rigid_errors']}", file=sys.stderr, flush=True)
        if paired.get("mud_errors"):
            print(f"[M3-compare] mud_errors: {paired['mud_errors']}", file=sys.stderr, flush=True)
        failed_checks = {
            k: v for k, v in paired.get("paired_checks", {}).items() if isinstance(v, bool) and not v
        }
        if failed_checks:
            print(f"[M3-compare] failed_paired_checks: {failed_checks}", file=sys.stderr, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
