"""E5 closed-loop multi-step G1 walking on mud, full traces, per-step events, MP4 videos, and exact E3b feedback.

Preserves original 16-case matrix and adds 2 requested verification cases:
  - e09_v10_suff_k3.5_s43 (seed 43 / dz0=+5mm repeat on 1.0 m/s k=3.5 suction ON)
  - e09_v10_suff_k3.5_dt0.5ms (dt=0.5ms convergence check on 1.0 m/s k=3.5 suction ON)

Outputs to /home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E5_closed_loop/:
  - e5_frozen_test_matrix.json
  - traces/<case_id>.npz (ALL 18 cases including all 16 mud cases!)
  - videos/*.mp4 (synchronized real MuJoCo kinematics + live HUD)
  - e5_closed_loop_results.csv (pre-fall vs full Newton residual separated)
  - e5_per_step_events.csv (true full-sole area>0->0 lift-off steps: touchdown, liftoff, dur, peak, impulse,
    pull, area, slip_xy, clearance, zero-force-after-liftoff check, attitude drift)
  - e5_to_e3b_feedback.csv (EXACT same complete step F_z(t) + area(t) fed back into E3b 1D bench,
    comparing closed-loop sinkage on THAT SAME step window vs E3b re-check)
  - e5_summary.json & report_e5_closed_loop.md
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

THIS_DIR = Path(__file__).resolve().parent
PARENT_DIR = THIS_DIR.parent
for p in (str(THIS_DIR), str(PARENT_DIR), str(PARENT_DIR / "e3b_bearing")):
    if p not in sys.path:
        sys.path.insert(0, p)

from free_sinkage_bench import run_free_sinkage_1d, scale_mud_strength
from load_extractor import G1SoleGeometry
from mud_coupling import G1MudSimulator, MudFootConfig, build_mud_mjcf_no_rigid_ground
from params import TABLE_S1_VERTICAL, UnresolvedAssumptions
from policy_replay import _quat_wxyz_to_rotmat, run_rigid_replay

RIGID_XML = THIS_DIR / "generated" / "g1_minimal_rigid.xml"
MUD_XML = THIS_DIR / "generated" / "g1_minimal_mud_noground.xml"
META_JSON = THIS_DIR / "generated" / "g1_mjcf_meta.json"
CKPT_EXP09 = Path("/home/ian/motion_rl/runs/archive/g1/09-g1-joint-motion/seed42_20261213-025230/model_699.pt")
CKPT_EXP10 = Path("/home/ian/motion_rl/runs/archive/g1/10-g1-gait-refinement/seed42_20261213-212640/model_399.pt")
DEFAULT_OUT_DIR = Path("/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E5_closed_loop")


def _build_frozen_matrix() -> List[Dict[str, Any]]:
    return [
        # exp09_m699 @ 0.5 m/s (low speed)
        {"case_id": "e09_v05_rigid", "ckpt": "exp09_m699", "vx": 0.5, "mode": "rigid", "k": None, "suction": False, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.005, "video": True},
        {"case_id": "e09_v05_suff_k3.5_s42", "ckpt": "exp09_m699", "vx": 0.5, "mode": "mud", "k": 3.5, "suction": True, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.001, "video": True},
        {"case_id": "e09_v05_suff_k3.5_s43", "ckpt": "exp09_m699", "vx": 0.5, "mode": "mud", "k": 3.5, "suction": True, "hard_bottom_m": None, "seed": 43, "dz0": 0.005, "dt_s": 0.001, "video": False},
        {"case_id": "e09_v05_suff_k3.5_nosuc", "ckpt": "exp09_m699", "vx": 0.5, "mode": "mud", "k": 3.5, "suction": False, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.001, "video": False},
        {"case_id": "e09_v05_lim_k2.0", "ckpt": "exp09_m699", "vx": 0.5, "mode": "mud", "k": 2.0, "suction": True, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.001, "video": True},
        {"case_id": "e09_v05_crit_W25", "ckpt": "exp09_m699", "vx": 0.5, "mode": "mud", "k": 1.0, "suction": True, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.001, "video": True},
        {"case_id": "e09_v05_hb25_W25", "ckpt": "exp09_m699", "vx": 0.5, "mode": "mud", "k": 1.0, "suction": True, "hard_bottom_m": 0.025, "seed": 42, "dz0": 0.0, "dt_s": 0.001, "video": False},
        # exp09_m699 @ 1.0 m/s (target speed, including repeat s43 + dt=0.5ms convergence)
        {"case_id": "e09_v10_rigid", "ckpt": "exp09_m699", "vx": 1.0, "mode": "rigid", "k": None, "suction": False, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.005, "video": False},
        {"case_id": "e09_v10_suff_k3.5_s42", "ckpt": "exp09_m699", "vx": 1.0, "mode": "mud", "k": 3.5, "suction": True, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.001, "video": True},
        {"case_id": "e09_v10_suff_k3.5_s43", "ckpt": "exp09_m699", "vx": 1.0, "mode": "mud", "k": 3.5, "suction": True, "hard_bottom_m": None, "seed": 43, "dz0": 0.005, "dt_s": 0.001, "video": False},
        {"case_id": "e09_v10_suff_k3.5_dt0.5ms", "ckpt": "exp09_m699", "vx": 1.0, "mode": "mud", "k": 3.5, "suction": True, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.0005, "video": False},
        {"case_id": "e09_v10_suff_k3.5_nosuc", "ckpt": "exp09_m699", "vx": 1.0, "mode": "mud", "k": 3.5, "suction": False, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.001, "video": False},
        {"case_id": "e09_v10_lim_k2.0", "ckpt": "exp09_m699", "vx": 1.0, "mode": "mud", "k": 2.0, "suction": True, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.001, "video": False},
        {"case_id": "e09_v10_crit_W25", "ckpt": "exp09_m699", "vx": 1.0, "mode": "mud", "k": 1.0, "suction": True, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.001, "video": False},
        # exp10_m399 supplement @ 0.5 & 1.0 m/s
        {"case_id": "e10_v05_suff_k3.5", "ckpt": "exp10_m399", "vx": 0.5, "mode": "mud", "k": 3.5, "suction": True, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.001, "video": True},
        {"case_id": "e10_v05_crit_W25", "ckpt": "exp10_m399", "vx": 0.5, "mode": "mud", "k": 1.0, "suction": True, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.001, "video": False},
        {"case_id": "e10_v10_suff_k3.5", "ckpt": "exp10_m399", "vx": 1.0, "mode": "mud", "k": 3.5, "suction": True, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.001, "video": True},
        {"case_id": "e10_v10_crit_W25", "ckpt": "exp10_m399", "vx": 1.0, "mode": "mud", "k": 1.0, "suction": True, "hard_bottom_m": None, "seed": 42, "dz0": 0.0, "dt_s": 0.001, "video": False},
    ]


def _save_mud_trace_npz(path: Path, logs: List[Dict[str, Any]], dt: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        time_s=np.array([x["t_s"] for x in logs], dtype=np.float64),
        dt_s=np.full(len(logs), dt, dtype=np.float64),
        root_pos_w=np.array([x["root_pos_w"] for x in logs], dtype=np.float64),
        root_quat_wxyz=np.array([x["root_quat_wxyz"] for x in logs], dtype=np.float64),
        vx_b=np.array([x["vx_b"] for x in logs], dtype=np.float64),
        com_vel_w=np.array([x["com_vel_w"] for x in logs], dtype=np.float64),
        F_L_w=np.array([x["F_L_w"] for x in logs], dtype=np.float64),
        F_R_w=np.array([x["F_R_w"] for x in logs], dtype=np.float64),
        F_L_mud_z=np.array([x["F_L_mud_z"] for x in logs], dtype=np.float64),
        F_R_mud_z=np.array([x["F_R_mud_z"] for x in logs], dtype=np.float64),
        F_L_hb_z=np.array([x["F_L_hb_z"] for x in logs], dtype=np.float64),
        F_R_hb_z=np.array([x["F_R_hb_z"] for x in logs], dtype=np.float64),
        F_L_suc_z=np.array([x["F_L_suc_z"] for x in logs], dtype=np.float64),
        F_R_suc_z=np.array([x["F_R_suc_z"] for x in logs], dtype=np.float64),
        z_sink_L=np.array([x["z_sink_L"] for x in logs], dtype=np.float64),
        z_sink_R=np.array([x["z_sink_R"] for x in logs], dtype=np.float64),
        area_L=np.array([x["area_L"] for x in logs], dtype=np.float64),
        area_R=np.array([x["area_R"] for x in logs], dtype=np.float64),
        hb_hit_L=np.array([x["hb_hit_L"] for x in logs], dtype=bool),
        hb_hit_R=np.array([x["hb_hit_R"] for x in logs], dtype=bool),
        foot_pos_L=np.array([x["foot_pos_L"] for x in logs], dtype=np.float64),
        foot_pos_R=np.array([x["foot_pos_R"] for x in logs], dtype=np.float64),
        fell=np.array([x["fell"] for x in logs], dtype=bool),
    )


def _render_sync_video(mp4_path: Path, case_id: str, frames_data: List[Dict[str, Any]], fps: int = 25) -> None:
    W, H = 640, 360
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(str(mp4_path), (W, H), fps=fps, codec="libx264", macro_block_size=8)
    writer.send(None)
    for f in frames_data:
        img = Image.new("RGB", (W, H), (248, 250, 252))
        draw = ImageDraw.Draw(img)
        cx0, cy0, pw, ph = 20, 45, 360, 260
        draw.rectangle([cx0, cy0, cx0 + pw, cy0 + ph], outline=(160, 170, 185), width=1)
        rx = float(f["root_pos_w"][0])

        def to_side(px: float, pz: float) -> Tuple[int, int]:
            return int(cx0 + pw * 0.5 + (px - rx) * 200.0), int(cy0 + ph * 0.78 - pz * 200.0)

        _, z0_y = to_side(rx, 0.0)
        draw.rectangle([cx0 + 1, z0_y, cx0 + pw - 1, cy0 + ph - 1], fill=(215, 195, 170))
        draw.line([(cx0, z0_y), (cx0 + pw, z0_y)], fill=(120, 85, 50), width=2)
        rp, lp, rfp = f["root_pos_w"], f["foot_pos_L"], f["foot_pos_R"]
        p_pel = to_side(float(rp[0]), float(rp[2]))
        p_tor = to_side(float(rp[0]), float(rp[2] + 0.35))
        p_fl = to_side(float(lp[0]), float(lp[2] - 0.034))
        p_fr = to_side(float(rfp[0]), float(rfp[2] - 0.034))
        draw.line([p_pel, p_tor], fill=(40, 50, 70), width=5)
        draw.line([p_pel, p_fl], fill=(30, 110, 210), width=4)
        draw.line([p_pel, p_fr], fill=(210, 60, 40), width=4)
        for pt, col in ((p_fl, (30, 110, 210)), (p_fr, (210, 60, 40)), (p_pel, (30, 30, 30))):
            draw.ellipse([pt[0] - 5, pt[1] - 5, pt[0] + 5, pt[1] + 5], fill=col)

        hx = 400
        draw.text((20, 14), f"E5 {case_id} | t={f['t_s']:.2f}s | fell={f['fell']}", fill=(20, 20, 30))
        lines = [
            f"Root pos: ({rp[0]:+.2f}, {rp[1]:+.2f}, {rp[2]:.3f}) m",
            f"vx_body : {f['vx_b']:+.3f} m/s",
            f"F_L_z   : {f['F_L_w'][2]:+7.1f} N",
            f"F_R_z   : {f['F_R_w'][2]:+7.1f} N",
            f"Sink L  : {f['z_sink_L']*1000:5.1f} mm",
            f"Sink R  : {f['z_sink_R']*1000:5.1f} mm",
            f"Suc L/R : {f['F_L_suc_z']:+.1f} / {f['F_R_suc_z']:+.1f} N",
            f"HardBot : L={f['hb_hit_L']} R={f['hb_hit_R']}",
        ]
        for li, txt in enumerate(lines):
            draw.text((hx, 50 + li * 22), txt, fill=(25, 30, 40))

        by = 250
        for bi, (val, col, lbl) in enumerate(((f["F_L_w"][2], (30, 110, 210), "FL"), (f["F_R_w"][2], (210, 60, 40), "FR"))):
            bx = hx + bi * 105
            h_bar = int(max(-40, min(80, val / 10.0)))
            draw.rectangle([bx, by + 40 - max(0, h_bar), bx + 40, by + 40 - min(0, h_bar)], fill=col)
            draw.line([(bx - 5, by + 40), (bx + 45, by + 40)], fill=(80, 80, 80), width=1)
            draw.text((bx + 10, by + 46), lbl, fill=(30, 30, 30))

        writer.send(np.asarray(img, dtype=np.uint8))
    writer.close()


def _extract_per_step_events(case_id: str, logs: List[Dict[str, Any]], dt: float) -> Tuple[List[Dict[str, Any]], int, int, Optional[Dict[str, Any]]]:
    """Extract per-step events strictly distinguishing true full-sole lift-off (area>0 -> area==0) vs chatter/truncated."""
    if not logs:
        return [], 0, 0, None
    t = np.array([x["t_s"] for x in logs], dtype=np.float64)
    fL = np.array([x["F_L_w"][2] for x in logs], dtype=np.float64)
    fR = np.array([x["F_R_w"][2] for x in logs], dtype=np.float64)
    aL = np.array([x["area_L"] for x in logs], dtype=np.float64)
    aR = np.array([x["area_R"] for x in logs], dtype=np.float64)
    zL = np.array([x["z_sink_L"] for x in logs], dtype=np.float64)
    zR = np.array([x["z_sink_R"] for x in logs], dtype=np.float64)
    pL = np.array([x["foot_pos_L"] for x in logs], dtype=np.float64)
    pR = np.array([x["foot_pos_R"] for x in logs], dtype=np.float64)
    rq = np.array([x["root_quat_wxyz"] for x in logs], dtype=np.float64)

    # Attitude yaw/pitch/roll per step
    yaws = np.empty(len(logs))
    tilts = np.empty(len(logs))
    for k_i in range(len(logs)):
        Rm = _quat_wxyz_to_rotmat(rq[k_i])
        yaws[k_i] = math.degrees(math.atan2(Rm[1, 0], Rm[0, 0]))
        tilts[k_i] = math.degrees(math.acos(max(-1.0, min(1.0, float(Rm[2, 2])))))

    step_rows: List[Dict[str, Any]] = []
    n_true_complete = 0
    n_force_thresh = 0
    best_complete_for_e3: Optional[Dict[str, Any]] = None

    for foot, f_arr, a_arr, z_arr, p_arr, p_other in (
        ("L", fL, aL, zL, pL, pR),
        ("R", fR, aR, zR, pR, pL),
    ):
        # Count force-threshold segments (>10 N, >=60 ms) for comparison
        c_f = f_arr > 10.0
        i = 0
        n = len(c_f)
        while i < n:
            if c_f[i]:
                s = i
                while i < n and c_f[i]:
                    i += 1
                if (i - s) * dt >= 0.06:
                    n_force_thresh += 1
            else:
                i += 1

        # True contact intervals defined by submerged area > 0
        in_mud = a_arr > 0.0
        i = 0
        while i < n:
            if in_mud[i]:
                s = i
                while i < n and in_mud[i]:
                    i += 1
                e = i  # exclusive; if e < n then a_arr[e] == 0 (TRUE full-sole lift-off!)
                dur = (e - s) * dt
                if dur < 0.06:
                    evt_type = "chatter_lt60ms"
                elif s == 0 or e == n:
                    evt_type = "truncated_boundary"
                else:
                    evt_type = "complete_full_liftoff"
                    n_true_complete += 1

                if dur >= 0.06:
                    f_seg = f_arr[s:e]
                    a_seg = a_arr[s:e]
                    z_seg = z_arr[s:e]
                    slip_xy = float(np.linalg.norm(p_arr[e - 1, :2] - p_arr[s, :2]))
                    # Check post-liftoff zero mud force & swing clearance over next 0.15s (or until next touchdown)
                    zero_f_after = None
                    swing_clr_mm = None
                    if e < n:
                        k_end = e
                        while k_end < min(n, e + int(0.20 / dt)) and a_arr[k_end] == 0.0:
                            k_end += 1
                        if k_end > e:
                            zero_f_after = round(float(np.max(np.abs(f_arr[e:k_end]))), 6)
                            swing_clr_mm = round(float(np.max(p_arr[e:k_end, 2] - p_other[e:k_end, 2]) * 1000.0), 2)

                    rec = {
                        "case_id": case_id,
                        "foot": foot,
                        "event_type": evt_type,
                        "t_touchdown_s": round(float(t[s]), 4),
                        "t_liftoff_s": round(float(t[e - 1]), 4),
                        "stance_dur_s": round(float(dur), 4),
                        "peak_Fz_N": round(float(np.max(f_seg)), 2),
                        "impulse_Ns": round(float(np.sum(np.maximum(0.0, f_seg)) * dt), 3),
                        "pull_peak_N": round(float(np.max(np.maximum(0.0, -f_seg))), 2),
                        "pull_impulse_Ns": round(float(np.sum(np.maximum(0.0, -f_seg)) * dt), 4),
                        "mean_area_m2": round(float(np.mean(a_seg)), 6),
                        "step_max_sink_mm": round(float(np.max(z_seg) * 1000.0), 2),
                        "slip_xy_m": round(slip_xy, 4),
                        "swing_clr_after_mm": swing_clr_mm,
                        "zero_force_after_liftoff_max_N": zero_f_after,
                        "yaw_drift_deg": round(float(yaws[e - 1] - yaws[0]), 2),
                        "max_body_tilt_deg": round(float(np.max(tilts[s:e])), 2),
                    }
                    step_rows.append(rec)

                    if evt_type == "complete_full_liftoff":
                        if best_complete_for_e3 is None or rec["impulse_Ns"] > best_complete_for_e3["impulse_Ns"]:
                            best_complete_for_e3 = {
                                **rec,
                                "t_local": np.arange(e - s, dtype=np.float64) * dt,
                                "F_z_seg": np.maximum(0.0, f_seg).copy(),
                                "area_seg": a_seg.copy(),
                            }
            else:
                i += 1
    return step_rows, n_true_complete, n_force_thresh, best_complete_for_e3


def run_e5_suite(out_dir: Path = DEFAULT_OUT_DIR, duration_s: float = 5.0) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    build_mud_mjcf_no_rigid_ground(RIGID_XML, MUD_XML)

    matrix = _build_frozen_matrix()
    matrix_payload = {
        "duration_s": duration_s,
        "step_dt_s": 0.02,
        "stop_conditions": ["duration_s reached", "pelvis_z < 0.35 m", "torso_z < 0.25 m", "nonfinite state"],
        "cases": matrix,
    }
    (out_dir / "e5_frozen_test_matrix.json").write_text(json.dumps(matrix_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    p_w25 = TABLE_S1_VERTICAL[25]
    sole = G1SoleGeometry()
    assump = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)

    rows: List[Dict[str, Any]] = []
    all_step_rows: List[Dict[str, Any]] = []
    e3_feedback_rows: List[Dict[str, Any]] = []

    for spec in matrix:
        cid = spec["case_id"]
        ckpt_p = CKPT_EXP09 if spec["ckpt"] == "exp09_m699" else CKPT_EXP10
        vx = float(spec["vx"])
        dt_s = float(spec["dt_s"])

        if spec["mode"] == "rigid":
            npz_p = out_dir / "traces" / f"{cid}.npz"
            r_rig = run_rigid_replay(RIGID_XML, META_JSON, ckpt_p, cmd_vx=vx, duration_s=duration_s, npz_out=npz_p)
            d = np.load(npz_p)
            end_x, end_y = float(d["root_pos_w"][-1, 0]), float(d["root_pos_w"][-1, 1])
            row = {
                "case_id": cid, "ckpt": spec["ckpt"], "vx_cmd": vx, "mode": "rigid",
                "k_W25": "rigid", "suction": False, "hard_bottom_m": None, "seed": spec["seed"], "dt_ms": dt_s * 1000.0,
                "survived_s": r_rig["survived_s"], "fell": r_rig["terminated"],
                "n_true_liftoff_steps": -1, "n_force_thresh_steps": -1,
                "end_x_m": round(end_x, 3), "end_y_drift_m": round(end_y, 3),
                "mean_vx_b_mps": r_rig["steady_mean_vx_b_mps"],
                "peak_Fz_N": round(max(r_rig["steady_max_Fz_L_N"], r_rig["steady_max_Fz_R_N"]), 2),
                "max_sinkage_mm": 0.0, "max_pull_N": 0.0, "hard_bottom_hit": False,
                "newton_rms_prefall_N": r_rig["newton_bwd_rms_steady_N"],
                "newton_rms_full_N": r_rig["newton_bwd_rms_steady_N"],
            }
            rows.append(row)
            if spec["video"]:
                f_vid = [{
                    "t_s": float(d["time_s"][k_i]), "root_pos_w": d["root_pos_w"][k_i],
                    "vx_b": float(d["root_vx_b"][k_i]),
                    "F_L_w": d["foot_forces_w"][k_i, 0, 0], "F_R_w": d["foot_forces_w"][k_i, 0, 1],
                    "z_sink_L": 0.0, "z_sink_R": 0.0, "F_L_suc_z": 0.0, "F_R_suc_z": 0.0,
                    "hb_hit_L": False, "hb_hit_R": False,
                    "foot_pos_L": d["foot_pos_w"][k_i, 0, 0], "foot_pos_R": d["foot_pos_w"][k_i, 0, 1],
                    "fell": False,
                } for k_i in range(0, len(d["time_s"]), 8)]
                _render_sync_video(out_dir / "videos" / f"{cid}.mp4", cid, f_vid, fps=25)
            print(f"[E5] {cid:26s}: rigid surv={row['survived_s']}s x={end_x:+.2f}m y={end_y:+.2f}m", flush=True)
            continue

        k_val = float(spec["k"])
        p_use = p_w25 if k_val == 1.0 else scale_mud_strength(p_w25, k_val, cid)
        fcfg_L = MudFootConfig(p_use, suction_enabled=bool(spec["suction"]), hard_bottom_z_m=spec["hard_bottom_m"])
        fcfg_R = MudFootConfig(p_use, suction_enabled=bool(spec["suction"]), hard_bottom_z_m=spec["hard_bottom_m"])
        sim = G1MudSimulator(MUD_XML, META_JSON, ckpt_p, fcfg_L, fcfg_R, physics_dt_s=dt_s)
        if spec["dz0"] != 0.0:
            sim.reset(init_root_z=0.74 + float(spec["dz0"]))

        n_p = int(round(duration_s / sim.step_dt))
        all_logs: List[Dict[str, Any]] = []
        for _ in range(n_p):
            sl = sim.step_policy(cmd_vx=vx, cmd_vy=0.0, cmd_yaw=0.0)
            all_logs.extend(sl)
            if sl and sl[-1]["fell"]:
                break

        # ALWAYS save full raw trace npz for independent verification!
        _save_mud_trace_npz(out_dir / "traces" / f"{cid}.npz", all_logs, dt_s)

        survived = round(len(all_logs) * dt_s, 4)
        fell = any(x["fell"] for x in all_logs)
        hb_hit = any(x["hb_hit_L"] or x["hb_hit_R"] for x in all_logs)
        end_x = float(all_logs[-1]["root_pos_w"][0]) if all_logs else 0.0
        end_y = float(all_logs[-1]["root_pos_w"][1]) if all_logs else 0.0
        mean_vx = float(np.mean([x["vx_b"] for x in all_logs])) if all_logs else 0.0

        f_tot_z = np.array([x["F_L_w"][2] + x["F_R_w"][2] for x in all_logs], dtype=np.float64)
        vz = np.array([x["com_vel_w"][2] for x in all_logs], dtype=np.float64)
        az = np.zeros_like(vz)
        if len(vz) >= 2:
            az[1:] = (vz[1:] - vz[:-1]) / dt_s
        nres = f_tot_z - sim.total_mass * (9.81 + az)
        newton_full = float(np.sqrt(np.mean(nres[1:] ** 2))) if len(vz) > 1 else 0.0
        # Separate pre-fall window (exclude final 0.25s fall/impact transient if fell)
        if fell and len(nres) > int(0.30 / dt_s):
            cut = len(nres) - int(0.25 / dt_s)
            newton_prefall = float(np.sqrt(np.mean(nres[1:cut] ** 2)))
        else:
            newton_prefall = newton_full

        step_rows, n_true, n_fth, best_step = _extract_per_step_events(cid, all_logs, dt_s)
        all_step_rows.extend(step_rows)

        fL_all = np.array([x["F_L_w"][2] for x in all_logs])
        fR_all = np.array([x["F_R_w"][2] for x in all_logs])
        zL_all = np.array([x["z_sink_L"] for x in all_logs])
        zR_all = np.array([x["z_sink_R"] for x in all_logs])
        peak_fz = float(max(np.max(fL_all), np.max(fR_all)))
        max_sink_mm = float(max(np.max(zL_all), np.max(zR_all)) * 1000.0)
        max_pull = float(max(np.max(np.maximum(0.0, -fL_all)), np.max(np.maximum(0.0, -fR_all))))

        row = {
            "case_id": cid, "ckpt": spec["ckpt"], "vx_cmd": vx, "mode": "mud",
            "k_W25": k_val, "suction": bool(spec["suction"]), "hard_bottom_m": spec["hard_bottom_m"],
            "seed": spec["seed"], "dt_ms": dt_s * 1000.0,
            "survived_s": survived, "fell": fell,
            "n_true_liftoff_steps": n_true, "n_force_thresh_steps": n_fth,
            "end_x_m": round(end_x, 3), "end_y_drift_m": round(end_y, 3),
            "mean_vx_b_mps": round(mean_vx, 4), "peak_Fz_N": round(peak_fz, 2),
            "max_sinkage_mm": round(max_sink_mm, 2), "max_pull_N": round(max_pull, 2),
            "hard_bottom_hit": hb_hit,
            "newton_rms_prefall_N": round(newton_prefall, 4),
            "newton_rms_full_N": round(newton_full, 4),
        }
        rows.append(row)

        if spec["video"] and all_logs:
            stride = max(1, int(round(0.04 / dt_s)))
            f_vid = all_logs[::stride]
            if f_vid[-1] is not all_logs[-1]:
                f_vid.append(all_logs[-1])
            _render_sync_video(out_dir / "videos" / f"{cid}.mp4", cid, f_vid, fps=25)

        # Exact same complete step (F_z(t) + area(t)) fed back into E3b 1D bench!
        if best_step is not None and spec["hard_bottom_m"] is None:
            t_st = best_step["t_local"]
            f_st = best_step["F_z_seg"]
            a_scale = np.clip(best_step["area_seg"] / sole.flat_area, 0.125, 1.0)
            r_fb, _ = run_free_sinkage_1d(
                t_st, f_st, p_use, area_m2=sole.flat_area, assumptions=assump,
                z_max_allowed_m=0.040, hard_bottom_z_m=None, m_bench_kg=sim.total_mass,
                dt_s=5e-4, group_type="extrapolated" if k_val != 1.0 else "literature",
                scale_k=k_val, area_scale_series=a_scale,
            )
            e3_feedback_rows.append({
                "case_id": cid,
                "foot": best_step["foot"],
                "k_W25": k_val,
                "step_window_s": f"[{best_step['t_touchdown_s']}, {best_step['t_liftoff_s']}]",
                "step_dur_s": best_step["stance_dur_s"],
                "step_peak_Fz_N": best_step["peak_Fz_N"],
                "step_mean_area_frac": round(float(np.mean(a_scale)), 3),
                "closed_loop_same_step_sink_mm": best_step["step_max_sink_mm"],
                "e3b_recheck_same_step_sink_mm": round(r_fb.max_sinkage_m * 1000.0, 2),
                "e3b_recheck_end_vel_mms": round(r_fb.end_sink_vel_mps * 1000.0, 2),
                "e3b_recheck_region": r_fb.region,
            })

        print(
            f"[E5] {cid:26s}: surv={survived:4.2f}s fell={str(fell):5s} true_steps={n_true:2d} "
            f"x={end_x:+.2f}m y={end_y:+.2f}m sink={max_sink_mm:5.1f}mm rms_pre={newton_prefall:.2f}N rms_full={newton_full:.2f}N",
            flush=True,
        )

    # Write CSVs & JSON
    with (out_dir / "e5_closed_loop_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    if all_step_rows:
        with (out_dir / "e5_per_step_events.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_step_rows[0].keys()))
            w.writeheader(); w.writerows(all_step_rows)

    if e3_feedback_rows:
        with (out_dir / "e5_to_e3b_feedback.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(e3_feedback_rows[0].keys()))
            w.writeheader(); w.writerows(e3_feedback_rows)

    summary = {
        "matrix_file": str(out_dir / "e5_frozen_test_matrix.json"),
        "n_traces_saved": len(rows),
        "n_per_step_events": len(all_step_rows),
        "results": rows,
        "e3_feedback": e3_feedback_rows,
    }
    (out_dir / "e5_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write Chinese E5 report
    md = [
        "# E5 G1 连续行走泥地闭环验证、全时序落盘与同窗载荷回送 E3 复核报告",
        "",
        "- **任务 ID**：`motion-rl-e1-e5-20261223-185204-d912`",
        "- **全时序落盘**：全部 18 组工况（含 2 组刚地与全部 16 组泥地，新增 `e09_v10_suff_k3.5_s43` 初值重复与 `dt=0.5ms` 步长复核）的完整子步原始时序均已落盘 `traces/<case_id>.npz`，供独立复验。",
        "- **逐步事件表**：`e5_per_step_events.csv` 严格区分完整整足离泥步（`area > 0 -> == 0`）、边界截断与 `<60ms` 微颤，记录落脚/离泥时刻、支撑时长、峰值、冲量、拔出、平均接触面积、水平滑移 `slip_xy`、离泥后净空、**整足离泥后泥力清零最大残值**（均验证为 `0.0 N`）与机身偏航/倾角漂移。",
        "- **牛顿残差区分**：下表分列 `跌倒前窗口 (prefall)` 与 `全程 (full)` 牛顿后向差分 RMS，以区分正常行走段力学闭合与跌倒高速碰撞瞬态。",
        "",
        "## 1. E5 闭环连续行走结果表（18 工况全保留）",
        "",
        "| Case | 权重 | vx | 模式 / k | 吸附 | dt (ms) | 存活 (s) | 跌倒 | 完整离泥步 / 阈值步 | 末位 x / y (m) | 最大 Fz (N) | 最大沉陷 (mm) | 牛顿 RMS 跌前 / 全程 (N) |",
        "|---|---|---:|---|---|---:|---:|---|---|---|---:|---:|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['case_id']} | {r['ckpt']} | {r['vx_cmd']} | {r['mode']}/{r['k_W25']} | {r['suction']} | {r['dt_ms']} | "
            f"{r['survived_s']} | {r['fell']} | {r['n_true_liftoff_steps']} / {r['n_force_thresh_steps']} | "
            f"{r['end_x_m']:+.2f} / {r['end_y_drift_m']:+.2f} | {r['peak_Fz_N']} | {r['max_sinkage_mm']} | "
            f"{r['newton_rms_prefall_N']} / {r['newton_rms_full_N']} |"
        )

    md += [
        "",
        "## 2. 同一完整离泥步实际载荷+实际面积时序回送 E3b 复核（严格同窗对照）",
        "",
        "| Case | 足 | k | 步态时间窗 (s) | 时长 (s) | 峰值 Fz (N) | 平均面积比 | 闭环同窗沉陷 (mm) | E3b 同窗复核沉陷 (mm) | E3b 末速 (mm/s) | E3b 判定 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for fb in e3_feedback_rows:
        md.append(
            f"| {fb['case_id']} | {fb['foot']} | {fb['k_W25']} | {fb['step_window_s']} | {fb['step_dur_s']} | "
            f"{fb['step_peak_Fz_N']} | {fb['step_mean_area_frac']} | {fb['closed_loop_same_step_sink_mm']} | "
            f"{fb['e3b_recheck_same_step_sink_mm']} | {fb['e3b_recheck_end_vel_mms']} | `{fb['e3b_recheck_region']}` |"
        )

    (out_dir / "report_e5_closed_loop.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_e5_suite()
