"""E4 batch runner: Convert G1 USD -> MJCF and run rigid-ground CPU policy replay for exp09_m699 & exp10_m399."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from policy_replay import run_rigid_replay
from usd_to_mjcf import DEFAULT_USD_PATH, convert_g1_usd_to_mjcf

DEFAULT_OUT_DIR = Path("/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E4_rigid_replay")
DEFAULT_CKPTS = {
    "exp09_m699": Path("/home/ian/motion_rl/runs/archive/g1/09-g1-joint-motion/seed42_20261213-025230/model_699.pt"),
    "exp10_m399": Path("/home/ian/motion_rl/runs/archive/g1/10-g1-gait-refinement/seed42_20261213-212640/model_399.pt"),
}
SPEEDS = [("steady_0.5", 0.5), ("steady_1", 1.0), ("steady_2", 2.0)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run E4 G1 USD->MJCF conversion and rigid-ground policy replay.")
    parser.add_argument("--usd", type=Path, default=DEFAULT_USD_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--duration", type=float, default=10.0)
    args = parser.parse_args()

    xml_path = THIS_DIR / "generated" / "g1_minimal_rigid.xml"
    meta_path = THIS_DIR / "generated" / "g1_mjcf_meta.json"
    mj_meta = convert_g1_usd_to_mjcf(args.usd, xml_path, meta_path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for ckpt_tag, ckpt_path in DEFAULT_CKPTS.items():
        for sk, vx in SPEEDS:
            npz_out = args.output_dir / ckpt_tag / f"{sk}.npz"
            res = run_rigid_replay(
                xml_path=xml_path,
                meta_path=meta_path,
                ckpt_path=ckpt_path,
                cmd_vx=vx,
                duration_s=args.duration,
                npz_out=npz_out,
            )
            row = {"ckpt_tag": ckpt_tag, "speed_key": sk, **res}
            rows.append(row)
            print(f"[E4] {ckpt_tag}/{sk}: survived={res['survived_s']}s vx={res['steady_mean_vx_b_mps']} root_z={res['steady_mean_root_z_m']} newton_rms={res['newton_bwd_rms_steady_N']}N", flush=True)

    csv_path = args.output_dir / "e4_rigid_replay_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary_json = {
        "usd_path": str(args.usd),
        "usd_sha256": mj_meta["usd_sha256"],
        "xml_path": str(xml_path),
        "total_mass_kg": mj_meta["total_mass_kg"],
        "num_bodies": mj_meta["num_bodies"],
        "num_joints": mj_meta["num_joints"],
        "physics_dt_s": mj_meta["physics_dt_s"],
        "decimation": mj_meta["decimation"],
        "results": rows,
    }
    (args.output_dir / "e4_rigid_replay_summary.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
