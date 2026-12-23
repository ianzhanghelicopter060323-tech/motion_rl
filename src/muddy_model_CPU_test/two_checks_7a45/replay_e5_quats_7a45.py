"""Read-only replay of existing E5 mud configs to record exact PRE-STEP foot quaternions & positions for Task B.

Writes ONLY to runs/muddy_model_CPU_results/two_checks_7a45/check_b/replayed_e5_quats/
(never modifies E1_E5/E5_closed_loop/).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
MUD_ROOT = THIS_DIR.parent
REPO_ROOT = MUD_ROOT.parents[1]
for p in (str(MUD_ROOT), str(MUD_ROOT / "e3b_bearing"), str(MUD_ROOT / "e4_mujoco")):
    if p not in sys.path:
        sys.path.insert(0, p)

from free_sinkage_bench import scale_mud_strength
from mud_coupling import G1MudSimulator, MudFootConfig, build_mud_mjcf_no_rigid_ground
from params import TABLE_S1_VERTICAL

RIGID_XML = MUD_ROOT / "e4_mujoco/generated/g1_minimal_rigid.xml"
MUD_XML = MUD_ROOT / "e4_mujoco/generated/g1_minimal_mud_noground.xml"
META_JSON = MUD_ROOT / "e4_mujoco/generated/g1_mjcf_meta.json"
CKPT_EXP09 = REPO_ROOT / "runs/archive/g1/09-g1-joint-motion/seed42_20261213-025230/model_699.pt"
CKPT_EXP10 = REPO_ROOT / "runs/archive/g1/10-g1-gait-refinement/seed42_20261213-212640/model_399.pt"
OUT_DIR = REPO_ROOT / "runs/muddy_model_CPU_results/two_checks_7a45/check_b/replayed_e5_quats"

REPLAY_CASES = [
    ("e09_v10_suff_k3.5_s42", CKPT_EXP09, 1.0, 3.5, 5.0),
    ("e09_v05_suff_k3.5_s42", CKPT_EXP09, 0.5, 3.5, 3.0),
    ("e09_v10_lim_k2.0", CKPT_EXP09, 1.0, 2.0, 3.0),
    ("e10_v05_suff_k3.5", CKPT_EXP10, 0.5, 3.5, 3.0),
    ("e10_v10_suff_k3.5", CKPT_EXP10, 1.0, 3.5, 2.0),
]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_mud_mjcf_no_rigid_ground(RIGID_XML, MUD_XML)
    p_w25 = TABLE_S1_VERTICAL[25]

    manifest = []
    for cid, ckpt_p, vx, k_val, dur_s in REPLAY_CASES:
        p_use = scale_mud_strength(p_w25, k_val, cid)
        sim = G1MudSimulator(
            MUD_XML, META_JSON, ckpt_p,
            MudFootConfig(p_use, suction_enabled=True),
            MudFootConfig(p_use, suction_enabled=True),
            physics_dt_s=0.001,
        )
        n_p = int(round(dur_s / sim.step_dt))
        # Capture exact pre-step pose BEFORE each substep by reading initial pose then shifting post-step
        pre_pos_L = [sim.data.xpos[sim.left_bid].copy()]
        pre_pos_R = [sim.data.xpos[sim.right_bid].copy()]
        pre_quat_L = [sim.data.xquat[sim.left_bid].copy()]
        pre_quat_R = [sim.data.xquat[sim.right_bid].copy()]

        all_logs = []
        for _ in range(n_p):
            sl = sim.step_policy(cmd_vx=vx, cmd_vy=0.0, cmd_yaw=0.0)
            for rec in sl:
                all_logs.append(rec)
                pre_pos_L.append(rec["foot_pos_L"].copy())
                pre_pos_R.append(rec["foot_pos_R"].copy())
                pre_quat_L.append(rec["foot_quat_L"].copy())
                pre_quat_R.append(rec["foot_quat_R"].copy())
            if sl and sl[-1]["fell"]:
                break

        n = len(all_logs)
        npz_p = OUT_DIR / f"{cid}.npz"
        np.savez_compressed(
            npz_p,
            time_s=np.array([x["t_s"] for x in all_logs], dtype=np.float64),
            dt_s=np.full(n, 0.001, dtype=np.float64),
            F_L_w=np.array([x["F_L_w"] for x in all_logs], dtype=np.float64),
            F_R_w=np.array([x["F_R_w"] for x in all_logs], dtype=np.float64),
            z_sink_L=np.array([x["z_sink_L"] for x in all_logs], dtype=np.float64),
            z_sink_R=np.array([x["z_sink_R"] for x in all_logs], dtype=np.float64),
            area_L=np.array([x["area_L"] for x in all_logs], dtype=np.float64),
            area_R=np.array([x["area_R"] for x in all_logs], dtype=np.float64),
            pre_foot_pos_L=np.array(pre_pos_L[:n], dtype=np.float64),
            pre_foot_pos_R=np.array(pre_pos_R[:n], dtype=np.float64),
            pre_foot_quat_L=np.array(pre_quat_L[:n], dtype=np.float64),
            pre_foot_quat_R=np.array(pre_quat_R[:n], dtype=np.float64),
            fell=np.array([x["fell"] for x in all_logs], dtype=bool),
        )
        manifest.append({"case_id": cid, "vx": vx, "k_W25": k_val, "n_substeps": n, "npz": str(npz_p)})
        print(f"[replay_e5_quats] {cid}: saved {n} substeps to {npz_p.name}", flush=True)

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
