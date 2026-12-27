"""M3.9 Part 1: Local CPU Verification of WB_ADAPT (1.25 ms nominal) on H1 8.8 s & F >= 2.0 s.

Strictly reuses M3.8 CPU environment, frozen Mud Model V1.0 (W25), and original excitations:
  1. H1_guided_rig (8.8 s continuous impact):
     - Reuses verified M3.7-R r02 + M3.8 r01 EX traces (0.625, 0.3125, 0.15625, 0.078125 ms)
       with SHA256 & scalar cross-check.
     - Runs WB_ADAPT at nominal 1.25 ms, h/2 (0.625 ms), h/4 (0.3125 ms).
     - Performs exact variable-dt per-cycle event extraction & strict 4-gate + zero-nonconv
       + event + EX-reliability verification.
  2. F_closed_loop_2s (2.0 s closed-loop with Exp09 model_699.pt, 20 ms control period):
     - Runs EX at 0.625, 0.3125, 0.15625, 0.078125 ms (and 0.0390625 ms if needed for
       adjacent-pair EX reliability).
     - Runs WB_ADAPT at nominal 1.25 ms, h/2 (0.625 ms), h/4 (0.3125 ms).
     - Performs exact variable-dt contact/gait/fall event audit + strict 4-gate + zero-nonconv
       + event + EX-reliability verification.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch

from mud_CPU_env.exp_d_mujoco import (
    CONTROL_DT_S,
    DEFAULT_CKPT_PATH,
    DEFAULT_M3_CONTROL_NPZ,
    DEFAULT_META_PATH,
    DEFAULT_XML_PATH,
    StandaloneDualActor,
    _apply_g1_action_to_mujoco,
    _quat_wxyz_to_rotmat,
    _read_foot_state_world,
    _reset_to_m3_init,
    _smoothstep,
)
from mud_CPU_env.m36_mujoco_extract import build_sole_local_points
from mud_CPU_env.m37_coupling import M37RunSummary, M37SimConfig, run_m37_simulation
from mud_CPU_env.m37_experiments import _init_default_standing, _save_npz_trace
from mud_CPU_env.m37_gates import (
    VERDICT_FAIL,
    VERDICT_INSUFFICIENT,
    VERDICT_PASS,
    check_ex_ref_reliability,
    compare_two_m37_runs,
    evaluate_m37_method_sweep,
)
from mud_CPU_env.m37r_experiments import _guided_rig_wrench
from mud_CPU_env.m38_part_a import (
    M37R_R02_DIR,
    _dt_tag,
    _load_npz_dict,
    _sha256_file,
    _summary_from_m37r_dict,
    verify_npz_matches_summary,
)
from mud_CPU_env.m38_part_b import _single_wb_substep, enforce_wb_variant_iteration_gate
from mud_CPU_env.metrics import sanitize_json_value
from mud_GPU_env.batched_d4a import BatchedScalarMudChannel
from mud_GPU_env.batched_foot import quat_wxyz_to_rotmat
from mud_GPU_env.params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL, UnresolvedAssumptions

REPO_ROOT = Path(__file__).resolve().parents[2]
M38_R01_PART_A_DIR = REPO_ROOT / "runs/g1_mud/m38_ef62ad/r01/part_a"


# ---------------------------------------------------------------------------
# 1. Exact Variable-dt Cycle & Closed-Loop Event Extractors
# ---------------------------------------------------------------------------
def extract_mud_cycle_events_var_dt(
    trace: Dict[str, np.ndarray],
    fall_pelvis_z_m: float = 0.35,
    load_force_thresh_N: float = 50.0,
    pullout_suction_thresh_N: float = -10.0,
    min_airborne_s: float = 0.005,
    contact_depth_eps_m: float = 0.0,
) -> Dict[str, Any]:
    """Exact variable-dt push-pull-airborne-reentry cycle event extractor.

    Uses actual `t_start_s` and per-step `dt_s` (no constant-dt assumption).
    Excludes all samples at or after the first fall (`pelvis_z < fall_pelvis_z_m`).
    """
    t = np.asarray(trace["t_start_s"], dtype=np.float64)
    n = len(t)
    if n == 0:
        return sanitize_json_value(
            {
                "n_steps": 0,
                "fall_detected": False,
                "fall_time_s": None,
                "valid_complete_cycles": 0,
                "cycles": [],
                "all_airborne_zero_force": False,
                "all_history_released": False,
                "last_reentry_load_recovered": False,
                "first_entry_s": None,
                "first_liftoff_s": None,
                "first_reentry_s": None,
            }
        )

    if "dt_s" in trace:
        dt_arr = np.asarray(trace["dt_s"], dtype=np.float64)
    elif n >= 2:
        dt_arr = np.full(n, float(t[1] - t[0]), dtype=np.float64)
    else:
        dt_arr = np.zeros(n, dtype=np.float64)

    F_tot = np.asarray(trace["F_mud_z_total_N"], dtype=np.float64)
    sink = np.asarray(trace["foot_max_sinkage_m"], dtype=np.float64)
    max_sink = np.max(sink, axis=1)
    pelvis_z = np.asarray(trace["root_pos_w"][:, 2], dtype=np.float64)

    has_q = "max_q_thix" in trace
    has_s = "max_s_suction" in trace
    has_xi = "min_xi" in trace
    max_q = np.asarray(trace["max_q_thix"], dtype=np.float64) if has_q else None
    max_s = np.asarray(trace["max_s_suction"], dtype=np.float64) if has_s else None
    min_xi = np.asarray(trace["min_xi"], dtype=np.float64) if has_xi else None

    fall_idx_arr = np.where(pelvis_z < fall_pelvis_z_m)[0]
    fall_detected = bool(len(fall_idx_arr) > 0)
    fall_idx = int(fall_idx_arr[0]) if fall_detected else n
    fall_time_s = float(t[fall_idx]) if fall_detected else None

    state = 0
    air_run_start = -1
    air_run_dur = 0.0
    cycles: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    first_entry_s: Optional[float] = None
    first_liftoff_s: Optional[float] = None
    first_reentry_s: Optional[float] = None

    def _start_cycle(idx: int) -> Dict[str, Any]:
        return {
            "cycle_index": len(cycles) + 1,
            "entry_idx": idx,
            "entry_s": float(t[idx]),
            "pullout_start_idx": None,
            "pullout_start_s": None,
            "liftoff_idx": None,
            "liftoff_s": None,
            "reentry_idx": None,
            "reentry_s": None,
            "loaded_confirmed": False,
        }

    def _finalize_cycle(c: Dict[str, Any], reentry_idx: int) -> Dict[str, Any]:
        i0 = int(c["entry_idx"])
        i_lo = int(c["liftoff_idx"])
        i_re = int(reentry_idx)
        sl_mud = slice(i0, max(i0 + 1, i_lo))
        sl_air = slice(i_lo, max(i_lo + 1, i_re))
        sl_all = slice(i0, max(i0 + 1, i_re + 1))

        f_mud = F_tot[sl_mud]
        dt_mud = dt_arr[sl_mud]
        neg_imp = float(np.sum(np.minimum(f_mud, 0.0) * dt_mud))
        pos_imp = float(np.sum(np.maximum(f_mud, 0.0) * dt_mud))
        net_imp = float(np.sum(f_mud * dt_mud))
        air_res_F = float(np.max(np.abs(F_tot[sl_air]))) if i_re > i_lo else 0.0
        air_max_d = float(np.max(max_sink[sl_air])) if i_re > i_lo else 0.0
        air_q_max = float(np.max(np.abs(max_q[sl_air]))) if (has_q and i_re > i_lo) else None
        air_s_max = float(np.max(np.abs(max_s[sl_air]))) if (has_s and i_re > i_lo) else None
        air_xi_min = float(np.min(min_xi[sl_air])) if (has_xi and i_re > i_lo) else None

        hist_released_ok: Optional[bool] = None
        if has_q and has_s and has_xi and i_re > i_lo:
            hist_released_ok = bool(
                air_q_max == 0.0 and air_s_max == 0.0 and abs(air_xi_min - 1.0) <= 1e-12 and air_res_F == 0.0
            )
        elif has_q and i_re > i_lo:
            hist_released_ok = bool(air_q_max == 0.0 and air_res_F == 0.0)
        elif i_re > i_lo:
            hist_released_ok = bool(air_res_F == 0.0 and air_max_d <= contact_depth_eps_m)

        return {
            "cycle_index": c["cycle_index"],
            "entry_s": c["entry_s"],
            "pullout_start_s": c["pullout_start_s"],
            "liftoff_s": c["liftoff_s"],
            "reentry_s": float(t[i_re]),
            "airborne_duration_s": float(t[i_re] - c["liftoff_s"]),
            "peak_force_N": float(np.max(f_mud)),
            "min_force_N": float(np.min(f_mud)),
            "pos_impulse_Ns": pos_imp,
            "neg_impulse_Ns": neg_imp,
            "net_impulse_Ns": net_imp,
            "max_sinkage_mm": float(np.max(max_sink[sl_mud]) * 1000.0),
            "airborne_max_residual_F_N": air_res_F,
            "airborne_max_q_thix": air_q_max,
            "airborne_max_s_suction": air_s_max,
            "airborne_min_xi": air_xi_min,
            "history_released_ok": hist_released_ok,
            "min_pelvis_z_m": float(np.min(pelvis_z[sl_all])),
            "end_pelvis_z_m": float(pelvis_z[i_re]),
        }

    for i in range(fall_idx):
        in_mud = bool(max_sink[i] > contact_depth_eps_m)
        fz = float(F_tot[i])

        if state == 0:
            if in_mud:
                first_entry_s = float(t[i])
                cur = _start_cycle(i)
                if fz >= load_force_thresh_N:
                    cur["loaded_confirmed"] = True
                state = 1
        elif state == 1:
            assert cur is not None
            if in_mud:
                if fz >= load_force_thresh_N:
                    cur["loaded_confirmed"] = True
                if fz <= pullout_suction_thresh_N:
                    if cur["pullout_start_idx"] is None:
                        cur["pullout_start_idx"] = i
                        cur["pullout_start_s"] = float(t[i])
                    state = 2
            else:
                air_run_start = i
                air_run_dur = float(dt_arr[i])
                state = 3
        elif state == 2:
            assert cur is not None
            if not in_mud:
                air_run_start = i
                air_run_dur = float(dt_arr[i])
                state = 3
            elif fz >= load_force_thresh_N:
                cur["loaded_confirmed"] = True
        elif state == 3:
            assert cur is not None
            if not in_mud:
                air_run_dur += float(dt_arr[i])
                if air_run_dur >= min_airborne_s and (i - air_run_start + 1) >= 2:
                    cur["liftoff_idx"] = air_run_start
                    cur["liftoff_s"] = float(t[air_run_start])
                    if first_liftoff_s is None:
                        first_liftoff_s = float(t[air_run_start])
                    state = 4
            else:
                state = 2 if cur["pullout_start_idx"] is not None else 1
        elif state == 4:
            assert cur is not None
            if in_mud:
                if first_reentry_s is None:
                    first_reentry_s = float(t[i])
                if cur["loaded_confirmed"]:
                    cycles.append(_finalize_cycle(cur, i))
                cur = _start_cycle(i)
                if fz >= load_force_thresh_N:
                    cur["loaded_confirmed"] = True
                state = 1

    last_reentry_load_recovered = False
    if cycles and cur is not None:
        i_tail = int(cur["entry_idx"])
        if i_tail < fall_idx and float(np.max(F_tot[i_tail:fall_idx])) >= load_force_thresh_N:
            last_reentry_load_recovered = True

    all_air_zero = bool(cycles and all(c["airborne_max_residual_F_N"] == 0.0 for c in cycles))
    all_hist_rel = bool(cycles and all(c["history_released_ok"] is True for c in cycles))

    return sanitize_json_value(
        {
            "n_steps": n,
            "total_duration_s": float(np.sum(dt_arr)),
            "fall_detected": fall_detected,
            "fall_time_s": fall_time_s,
            "valid_complete_cycles": len(cycles),
            "cycles": cycles,
            "all_airborne_zero_force": all_air_zero,
            "all_history_released": all_hist_rel,
            "last_reentry_load_recovered": last_reentry_load_recovered,
            "first_entry_s": first_entry_s,
            "first_liftoff_s": first_liftoff_s,
            "first_reentry_s": first_reentry_s,
            "max_airborne_residual_force_N": float(max((c["airborne_max_residual_F_N"] for c in cycles), default=0.0)),
        }
    )


def analyze_closed_loop_events_var_dt(
    trace: Dict[str, np.ndarray],
    fall_pelvis_z_m: float = 0.35,
    min_stance_s: float = 0.02,
    min_swing_s: float = 0.01,
) -> Dict[str, Any]:
    """Audit closed-loop foot contact/liftoff/reentry events and fall status with exact variable dt."""
    t = np.asarray(trace["t_start_s"], dtype=np.float64)
    n = len(t)
    if "dt_s" in trace:
        dt_arr = np.asarray(trace["dt_s"], dtype=np.float64)
    elif n >= 2:
        dt_arr = np.full(n, float(t[1] - t[0]), dtype=np.float64)
    else:
        dt_arr = np.zeros(n, dtype=np.float64)

    fz = np.asarray(trace["F_mud_z_total_N"], dtype=np.float64)
    sink = np.asarray(trace["foot_max_sinkage_m"], dtype=np.float64)  # (N, 2)
    root = np.asarray(trace["root_pos_w"], dtype=np.float64)
    pelvis_z = root[:, 2]

    fall_idx_arr = np.where(pelvis_z < fall_pelvis_z_m)[0]
    fall_detected = bool(len(fall_idx_arr) > 0)
    fall_idx = int(fall_idx_arr[0]) if fall_detected else n
    fall_time_s = float(t[fall_idx]) if fall_detected else None

    per_foot: Dict[str, Dict[str, Any]] = {}
    for fi, fname in enumerate(("left", "right")):
        in_c = sink[:, fi] > 0.0
        touchdowns: List[float] = []
        liftoffs: List[float] = []
        state = False
        pending_dur = 0.0
        pending_start_idx = 0
        for i in range(n):
            val = bool(in_c[i])
            if val != state:
                if pending_dur == 0.0:
                    pending_start_idx = i
                pending_dur += float(dt_arr[i])
                thresh = min_stance_s if val else min_swing_s
                if pending_dur >= thresh:
                    state = val
                    if state:
                        touchdowns.append(float(t[pending_start_idx]))
                    else:
                        liftoffs.append(float(t[pending_start_idx]))
                    pending_dur = 0.0
            else:
                pending_dur = 0.0
        per_foot[fname] = {
            "n_touchdowns": len(touchdowns),
            "n_liftoffs": len(liftoffs),
            "touchdown_times_s": touchdowns,
            "liftoff_times_s": liftoffs,
            "contact_time_s": float(np.sum(dt_arr[in_c])),
            "max_sinkage_mm": float(np.max(sink[:, fi]) * 1000.0) if n > 0 else 0.0,
        }

    both_air = (sink[:, 0] <= 0.0) & (sink[:, 1] <= 0.0)
    air_res_F = float(np.max(np.abs(fz[both_air]))) if np.any(both_air) else 0.0
    any_contact = bool(np.any(sink > 0.0))
    has_gait_events = bool(
        any_contact
        and (per_foot["left"]["n_touchdowns"] >= 1 or per_foot["right"]["n_touchdowns"] >= 1)
        and air_res_F == 0.0
    )

    return sanitize_json_value(
        {
            "n_steps": n,
            "total_duration_s": float(np.sum(dt_arr)),
            "fall_detected": fall_detected,
            "fall_time_s": fall_time_s,
            "min_pelvis_z_m": float(np.min(pelvis_z)) if n > 0 else float("nan"),
            "final_pelvis_z_m": float(pelvis_z[-1]) if n > 0 else float("nan"),
            "final_pelvis_x_m": float(root[-1, 0]) if n > 0 else float("nan"),
            "final_pelvis_y_m": float(root[-1, 1]) if n > 0 else float("nan"),
            "both_airborne_max_residual_F_N": air_res_F,
            "per_foot": per_foot,
            "event_passed": has_gait_events,
            "event_reason": None if has_gait_events else f"any_contact={any_contact},air_res_F={air_res_F}",
        }
    )


# ---------------------------------------------------------------------------
# 2. Variable-dt WB_ADAPT Runner with State-Dependent External Wrench Support
# ---------------------------------------------------------------------------
def run_wb_adapt_m39(
    case_id: str,
    dt_ms: float,
    duration_s: float,
    control_mode: str,
    init_state_fn: Optional[Callable[[mujoco.MjModel, mujoco.MjData, Dict[str, Any]], None]] = None,
    external_pelvis_wrench_fn: Optional[Callable[[float], np.ndarray]] = None,
    external_pelvis_wrench_state_fn: Optional[Callable[[float, mujoco.MjModel, mujoco.MjData], np.ndarray]] = None,
    actor: Optional[StandaloneDualActor] = None,
    adapt_dt_min_ms: float = 0.15625,
) -> Tuple[M37RunSummary, Dict[str, np.ndarray], Dict[str, Any]]:
    """Run causal impact-adaptive WB_ADAPT with exact dt_hist and state-dependent wrench support."""
    t_wall0 = time.perf_counter()
    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    c_npz = np.load(DEFAULT_M3_CONTROL_NPZ, allow_pickle=False)
    m3_init = {
        "init_root_pos_w": np.asarray(c_npz["init_root_pos_w"][0], dtype=np.float64),
        "init_root_quat_wxyz": np.asarray(c_npz["init_root_quat_wxyz"][0], dtype=np.float64),
        "init_joint_pos": np.asarray(c_npz["init_joint_pos"][0], dtype=np.float64),
        "init_joint_vel": np.asarray(c_npz["init_joint_vel"][0], dtype=np.float64),
    }
    cmd = np.asarray(c_npz["command"][0, 0], dtype=np.float64)

    dt_nom_s = dt_ms * 1e-3
    decim = int(round(CONTROL_DT_S / dt_nom_s))
    n_control_steps = int(round(duration_s / CONTROL_DT_S))
    n_nom_substeps = n_control_steps * decim

    if control_mode == "closed_loop" and actor is None:
        ckpt = torch.load(DEFAULT_CKPT_PATH, map_location="cpu", weights_only=False)
        actor = StandaloneDualActor(ckpt["model_state_dict"])

    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    data = mujoco.MjData(model)
    data_pred = mujoco.MjData(model)
    model.opt.timestep = dt_nom_s

    isaac_to_mj = np.asarray(meta["isaac_to_mj"], dtype=np.int64)
    lower_ids = np.asarray(meta["lower_limb_gain_ids_isaac"], dtype=np.int64)
    q_def_isaac = np.asarray(meta["default_joint_pos_isaac"], dtype=np.float64)
    base_kp_isaac = np.asarray(meta["base_kp_isaac"], dtype=np.float64)
    base_kd_isaac = np.asarray(meta["base_kd_isaac"], dtype=np.float64)
    soft_lo = np.asarray(meta["soft_joint_pos_low_isaac"], dtype=np.float64)
    soft_hi = np.asarray(meta["soft_joint_pos_high_isaac"], dtype=np.float64)

    left_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"))
    right_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"))
    pelvis_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"))

    if init_state_fn is not None:
        init_state_fn(model, data, meta)
    else:
        _reset_to_m3_init(model, data, meta, m3_init)
    data.time = 0.0

    sole = G1SoleGeometry()
    pts_local, dA = build_sole_local_points(sole, nx=4, ny=2)
    params = TABLE_S1_VERTICAL[25]
    assumptions = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)
    mud_cfg = BatchedMudFootConfig(
        params=params,
        assumptions=assumptions,
        use_viscous_implicit_06kg=False,
        tangential_control_enabled=True,
        suction_enabled=True,
        hard_bottom_z_m=None,
        mud_surface_z=0.0,
    )
    channels = BatchedScalarMudChannel((1, 2, 8), params, assumptions, sigma_Y_mode="table", device="cpu", dtype=torch.float64)
    channels.reset()
    prev_d = torch.zeros((1, 2, 8), dtype=torch.float64)
    prev_u = torch.zeros((1, 2, 8), dtype=torch.float64)
    prev_sample_t: Optional[float] = None
    c_patch_full = float(dA * params.eta_inf / assumptions.Lc)

    kp_lower = base_kp_isaac[lower_ids].copy()
    kd_lower = base_kd_isaac[lower_ids].copy()
    executed_action = np.zeros(61, dtype=np.float64)
    phase = 0.0
    gate = 0.0

    def _build_obs_frame() -> np.ndarray:
        R_root = _quat_wxyz_to_rotmat(data.qpos[3:7])
        ang_vel_b = data.qvel[3:6].copy()
        proj_grav = R_root.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        q_rel = data.qpos[7:][isaac_to_mj] - q_def_isaac
        dq = data.qvel[6:][isaac_to_mj]
        ang = math.tau * phase
        phase_obs = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)
        return np.concatenate([ang_vel_b, proj_grav, cmd, q_rel, dq, executed_action, phase_obs])

    history_buf = np.tile(_build_obs_frame()[None, :], (5, 1))

    recs: List[Dict[str, Any]] = []
    pelvis_wrenches: List[np.ndarray] = []
    diverged = False
    anomalies: List[str] = []
    max_ncon = 0
    pc_nonconv_total = 0

    prev_in_mud = np.zeros(16, dtype=bool)
    prev_F_tot = 0.0
    prev2_F_tot = 0.0
    adapt_triggers = 0
    min_dt_used_s = dt_nom_s
    t_sim = 0.0
    max_ctrl_boundary_err_s = 0.0

    def _exec_real_substep(h_step: float, theta: float) -> Dict[str, Any]:
        nonlocal prev_d, prev_u, prev_sample_t, t_sim, max_ncon, pc_nonconv_total
        dt_hist = h_step if prev_sample_t is None else (t_sim - prev_sample_t)
        if external_pelvis_wrench_state_fn is not None:
            p_ext = external_pelvis_wrench_state_fn(t_sim, model, data)
        elif external_pelvis_wrench_fn is not None:
            p_ext = external_pelvis_wrench_fn(t_sim)
        else:
            p_ext = None
        pelvis_wrenches.append(np.zeros(6, dtype=np.float64) if p_ext is None else np.asarray(p_ext, dtype=np.float64).copy())
        rec, prev_d, prev_u = _single_wb_substep(
            model,
            data,
            data_pred,
            h_step,
            dt_hist,
            t_sim,
            theta,
            channels,
            prev_d,
            prev_u,
            pts_local,
            dA,
            c_patch_full,
            mud_cfg,
            left_bid,
            right_bid,
            pelvis_bid,
            p_ext,
        )
        prev_sample_t = t_sim
        t_sim += h_step
        recs.append(rec)
        max_ncon = max(max_ncon, rec["ncon"])
        pc_nonconv_total += rec["pc_nonconv"]
        return rec

    with torch.inference_mode():
        for cstep in range(n_control_steps):
            max_ctrl_boundary_err_s = max(max_ctrl_boundary_err_s, abs(t_sim - cstep * CONTROL_DT_S))
            if control_mode == "closed_loop":
                assert actor is not None
                frame = _build_obs_frame()
                if cstep > 0:
                    history_buf[:-1] = history_buf[1:]
                    history_buf[-1] = frame
                raw_act = actor.act_inference(
                    torch.from_numpy(frame[None, :]).float(),
                    torch.from_numpy(history_buf[None, :, :]).float(),
                )
                _, kp_lower, kd_lower, executed_action = _apply_g1_action_to_mujoco(
                    raw_act,
                    kp_lower,
                    kd_lower,
                    q_def_isaac,
                    base_kp_isaac,
                    base_kd_isaac,
                    soft_lo,
                    soft_hi,
                    lower_ids,
                    isaac_to_mj,
                    model,
                    data,
                )
            elif control_mode == "default_pd":
                for i_isaac, i_mj in enumerate(isaac_to_mj):
                    data.ctrl[int(i_mj)] = q_def_isaac[i_isaac]
                for i_isaac in lower_ids:
                    i_mj = int(isaac_to_mj[int(i_isaac)])
                    model.actuator_gainprm[i_mj, 0] = base_kp_isaac[int(i_isaac)]
                    model.actuator_biasprm[i_mj, 1] = -base_kp_isaac[int(i_isaac)]
                    model.actuator_biasprm[i_mj, 2] = -base_kd_isaac[int(i_isaac)]
            else:
                raise ValueError(f"Unsupported control_mode: {control_mode}")

            for nom_i in range(decim):
                fp0, fq0, fc0, flv0, fav0 = _read_foot_state_world(model, data, left_bid, right_bid)
                R0 = quat_wxyz_to_rotmat(torch.from_numpy(fq0)).numpy()
                z_pts = np.zeros(16, dtype=np.float64)
                u_pts = np.zeros(16, dtype=np.float64)
                for fi in range(2):
                    sl = slice(fi * 8, (fi + 1) * 8)
                    r_w = fp0[fi][None, :] + (pts_local @ R0[fi].T)
                    arm = r_w - fc0[fi][None, :]
                    v_w = flv0[fi][None, :] + np.cross(fav0[fi][None, :], arm)
                    z_pts[sl] = r_w[:, 2]
                    u_pts[sl] = -v_w[:, 2]

                cur_in_mud = z_pts < 0.0
                near_impact = (z_pts < 0.008) & (u_pts > 0.12)
                newly_entered = np.any(cur_in_mud & (~prev_in_mud))
                high_speed_mud = bool(np.any(cur_in_mud) and float(np.max(np.abs(u_pts[cur_in_mud]))) > 0.15)
                fast_force_jump = abs(prev_F_tot - prev2_F_tot) > 120.0

                n_sub = 1
                if newly_entered or np.any(near_impact) or high_speed_mud or fast_force_jump:
                    max_ratio = int(round(dt_ms / adapt_dt_min_ms))
                    n_sub = max(1, min(max_ratio, 8 if (newly_entered or high_speed_mud) else 4))
                    if n_sub > 1:
                        adapt_triggers += 1

                h_sub = dt_nom_s / float(n_sub)
                min_dt_used_s = min(min_dt_used_s, h_sub)
                for _s in range(n_sub):
                    rec = _exec_real_substep(h_sub, 1.0)
                    prev_in_mud = rec["in_mud_16"].copy()
                    prev2_F_tot = prev_F_tot
                    prev_F_tot = float(rec["F_mud_z_total_N"])

                if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                    diverged = True
                    anomalies.append(f"non_finite_state_cstep_{cstep}_nom_{nom_i}")
                    break
                if abs(float(data.qpos[2])) > 5.0 or float(np.max(np.abs(data.qvel))) > 1e4:
                    diverged = True
                    anomalies.append(f"blowup_cstep_{cstep}_nom_{nom_i}")
                    break

            if diverged:
                break

            trans = math.hypot(float(cmd[0]), float(cmd[1]))
            mag = max(trans, abs(float(cmd[2])))
            g_now = _smoothstep((mag - 0.05) / 0.20)
            walk_p = 1.2 - 0.4 * max(0.0, min(1.0, trans / 2.0))
            turn_p = 1.2 + (0.8 - 1.2) * max(0.0, min(1.0, abs(float(cmd[2]))))
            period = walk_p if trans > 0.05 else turn_p
            phase = (phase + CONTROL_DT_S * g_now / period) % 1.0
            gate = max(g_now, max(0.0, gate - CONTROL_DT_S / 0.30))

    wall_s = time.perf_counter() - t_wall0
    n_actual = len(recs)
    t_arr = np.array([r["t_start_s"] for r in recs], dtype=np.float64)
    dt_arr = np.array([r["dt_s"] for r in recs], dtype=np.float64)
    dt_hist_arr = np.array([r["dt_hist_s"] for r in recs], dtype=np.float64)
    mj_terr_arr = np.array([r["mj_time_err_s"] for r in recs], dtype=np.float64)
    fz_arr = np.array([r["F_mud_z_total_N"] for r in recs], dtype=np.float64)
    sink_arr = np.stack([r["foot_max_sinkage_m"] for r in recs], axis=0) if n_actual > 0 else np.zeros((0, 2))
    root_arr = np.stack([r["root_pos_w"] for r in recs], axis=0) if n_actual > 0 else np.zeros((0, 3))
    q_arr = np.array([r["max_q_thix"] for r in recs], dtype=np.float64)
    s_arr = np.array([r["max_s_suction"] for r in recs], dtype=np.float64)
    xi_arr = np.array([r["min_xi"] for r in recs], dtype=np.float64)
    ve_arr = np.array([r["v_pred_err"] for r in recs], dtype=np.float64)
    fe_arr = np.array([r["visc_err"] for r in recs], dtype=np.float64)
    lr_arr = np.array([r["lin_res"] for r in recs], dtype=np.float64)
    iters_arr = np.array([r["iters_used"] for r in recs], dtype=np.int32)
    wext_arr = np.stack(pelvis_wrenches, axis=0) if n_actual > 0 else np.zeros((0, 6))

    is_finite = bool((not diverged) and n_actual > 0 and np.all(np.isfinite(fz_arr)) and np.all(np.isfinite(root_arr)))
    if is_finite:
        max_sink_mm = float(np.max(sink_arr) * 1000.0)
        peak_F = float(np.max(fz_arr))
        min_F = float(np.min(fz_arr))
        net_imp = float(np.sum(fz_arr * dt_arr))
        pos_imp = float(np.sum(np.maximum(fz_arr, 0.0) * dt_arr))
        neg_imp = float(np.sum(np.minimum(fz_arr, 0.0) * dt_arr))
        final_pz = float(root_arr[-1, 2])
        tail_mask = t_arr >= (duration_s - 0.20)
        last_std = float(np.std(fz_arr[tail_mask])) if np.any(tail_mask) else 0.0
        v_rms = float(np.sqrt(np.mean(ve_arr * ve_arr)))
        v_max = float(np.max(ve_arr))
        f_rms = float(np.sqrt(np.mean(fe_arr * fe_arr)))
        f_max = float(np.max(fe_arr))
        max_lr = float(np.max(lr_arr))
    else:
        max_sink_mm = peak_F = min_F = net_imp = pos_imp = neg_imp = final_pz = last_std = float("nan")
        v_rms = v_max = f_rms = f_max = max_lr = 0.0

    # Actual dt_ms histogram
    dt_ms_rounded = np.round(dt_arr * 1000.0, 6)
    uniq_dts, uniq_counts = np.unique(dt_ms_rounded, return_counts=True)
    dt_hist_map = {f"{float(u):.6g}ms": int(c) for u, c in zip(uniq_dts, uniq_counts)}

    summary = M37RunSummary(
        case_id=case_id,
        method="WB_ADAPT",
        dt_ms=dt_ms,
        dt_s=dt_nom_s,
        duration_s=duration_s,
        n_substeps_target=n_actual if not diverged else n_nom_substeps,
        n_substeps_completed=n_actual,
        is_finite=is_finite,
        diverged=diverged,
        terminated_early=False,
        term_reason="none",
        anomaly_flags=anomalies,
        max_ncon=max_ncon,
        wall_time_s=wall_s,
        mean_step_us=(wall_s * 1e6 / max(n_actual, 1)),
        max_sinkage_mm=max_sink_mm,
        peak_force_N=peak_F,
        min_force_N=min_F,
        net_impulse_Ns=net_imp,
        pos_impulse_Ns=pos_imp,
        neg_impulse_Ns=neg_imp,
        final_pelvis_z_m=final_pz,
        last_0p2s_F_std_N=last_std,
        v_pred_err_rms=v_rms,
        v_pred_err_max=v_max,
        visc_force_mismatch_rms_N=f_rms,
        visc_force_mismatch_max_N=f_max,
        max_linear_res_norm=max_lr,
        pc_nonconverged_steps=pc_nonconv_total,
        pc_iters_max_used=int(np.max(iters_arr)) if n_actual > 0 else 0,
        pc_iters_mean_active=float(np.mean(iters_arr[iters_arr > 0])) if np.any(iters_arr > 0) else 0.0,
    )
    trace = {
        "t_start_s": t_arr,
        "dt_s": dt_arr,
        "dt_hist_s": dt_hist_arr,
        "F_mud_z_total_N": fz_arr,
        "foot_max_sinkage_m": sink_arr,
        "root_pos_w": root_arr,
        "max_q_thix": q_arr,
        "max_s_suction": s_arr,
        "min_xi": xi_arr,
        "pelvis_ext_wrench": wext_arr,
    }
    extra = sanitize_json_value(
        {
            "n_nominal_substeps": n_nom_substeps,
            "n_actual_substeps": n_actual,
            "substep_multiplier": float(n_actual) / max(n_nom_substeps, 1),
            "min_dt_used_ms": min_dt_used_s * 1000.0,
            "mean_dt_used_ms": float(np.mean(dt_arr) * 1000.0) if n_actual > 0 else float("nan"),
            "median_dt_used_ms": float(np.median(dt_arr) * 1000.0) if n_actual > 0 else float("nan"),
            "dt_ms_histogram": dt_hist_map,
            "adapt_triggers": adapt_triggers,
            "wall_time_s": wall_s,
            "wall_time_s_per_sim_s": wall_s / max(duration_s, 1e-9),
            "mean_step_us": wall_s * 1e6 / max(n_actual, 1),
            "total_time_covered_s": float(np.sum(dt_arr)),
            "final_mj_time_s": float(data.time),
            "max_mj_time_err_s": float(np.max(mj_terr_arr)) if n_actual > 0 else 0.0,
            "max_ctrl_boundary_err_s": max_ctrl_boundary_err_s,
        }
    )
    return summary, trace, extra


# ---------------------------------------------------------------------------
# 3. Per-Cycle Comparison Helper (Candidate vs Finest EX)
# ---------------------------------------------------------------------------
def compare_cycles_against_ref(
    cand_ev: Dict[str, Any],
    ref_ev: Dict[str, Any],
) -> Dict[str, Any]:
    cand_c = cand_ev.get("cycles", [])
    ref_c = ref_ev.get("cycles", [])
    n_pair = min(len(cand_c), len(ref_c))
    rows: List[Dict[str, Any]] = []
    for i in range(n_pair):
        cc, rc = cand_c[i], ref_c[i]
        pk_rel = (cc["peak_force_N"] - rc["peak_force_N"]) / max(abs(rc["peak_force_N"]), 1e-9)
        pos_rel = (cc["pos_impulse_Ns"] - rc["pos_impulse_Ns"]) / max(abs(rc["pos_impulse_Ns"]), 1e-9)
        neg_rel = (cc["neg_impulse_Ns"] - rc["neg_impulse_Ns"]) / max(abs(rc["neg_impulse_Ns"]), 1e-9)
        sink_diff = cc["max_sinkage_mm"] - rc["max_sinkage_mm"]
        rows.append(
            {
                "cycle_index": i + 1,
                "cand_peak_N": cc["peak_force_N"],
                "ref_peak_N": rc["peak_force_N"],
                "peak_rel_diff": pk_rel,
                "cand_pos_impulse_Ns": cc["pos_impulse_Ns"],
                "ref_pos_impulse_Ns": rc["pos_impulse_Ns"],
                "pos_impulse_rel_diff": pos_rel,
                "cand_neg_impulse_Ns": cc["neg_impulse_Ns"],
                "ref_neg_impulse_Ns": rc["neg_impulse_Ns"],
                "neg_impulse_rel_diff": neg_rel,
                "cand_max_sinkage_mm": cc["max_sinkage_mm"],
                "ref_max_sinkage_mm": rc["max_sinkage_mm"],
                "sinkage_diff_mm": sink_diff,
                "cand_airborne_res_F_N": cc["airborne_max_residual_F_N"],
                "cand_history_released_ok": cc["history_released_ok"],
            }
        )
    return sanitize_json_value(
        {
            "cand_valid_cycles": len(cand_c),
            "ref_valid_cycles": len(ref_c),
            "cycle_count_match": len(cand_c) == len(ref_c),
            "max_abs_cycle_peak_rel_diff": float(max((abs(r["peak_rel_diff"]) for r in rows), default=float("nan"))),
            "max_abs_cycle_pos_imp_rel_diff": float(max((abs(r["pos_impulse_rel_diff"]) for r in rows), default=float("nan"))),
            "max_abs_cycle_sink_diff_mm": float(max((abs(r["sinkage_diff_mm"]) for r in rows), default=float("nan"))),
            "per_cycle": rows,
        }
    )


# ---------------------------------------------------------------------------
# 4. Run Case 1: H1_guided_rig (8.8 s)
# ---------------------------------------------------------------------------
def run_h1_8p8s_verification(out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[M3.9 Local] Loading verified EX references for H1_guided_rig (8.8 s)...", flush=True)

    # Load verified M3.8 r01 part_a1_h1_reference.json for EX 0.625, 0.3125, 0.15625, 0.078125 ms
    m38_a1 = json.loads((M38_R01_PART_A_DIR / "part_a1_h1_reference.json").read_text(encoding="utf-8"))
    r02_data = json.loads((M37R_R02_DIR / "r02_summary.json").read_text(encoding="utf-8"))
    r02_ex_map = {float(it["dt_ms"]): _summary_from_m37r_dict(it["summary"]) for it in r02_data["R2"]["H1_guided_rig"] if it["method"] == "EX"}

    ex_runs: List[M37RunSummary] = []
    ex_traces: Dict[float, Dict[str, np.ndarray]] = {}
    ex_events: Dict[float, Dict[str, Any]] = {}
    ex_provenance: Dict[str, Any] = {}

    for dt_ms in (0.625, 0.3125, 0.15625, 0.078125):
        if dt_ms in (0.625, 0.3125):
            npz_path = M37R_R02_DIR / "traces" / "H1_guided_rig" / "EX" / f"{_dt_tag(dt_ms)}.npz"
            s = r02_ex_map[dt_ms]
            tr = _load_npz_dict(npz_path)
            ver = verify_npz_matches_summary(tr, s)
            if not ver["matched"]:
                raise RuntimeError(f"Reused EX {dt_ms} ms NPZ mismatch: {ver}")
            source = "reused_m37r_r02"
        else:
            npz_path = M38_R01_PART_A_DIR / "traces" / "H1_guided_rig" / "EX" / f"{_dt_tag(dt_ms)}.npz"
            tr = _load_npz_dict(npz_path)
            # Reconstruct exact M37RunSummary from NPZ + M3.8 A1 table
            a1_row = next(r for r in m38_a1["runs_table"] if r["method"] == "EX" and abs(float(r["dt_ms"]) - dt_ms) < 1e-9)
            dt_s = dt_ms * 1e-3
            fz = np.asarray(tr["F_mud_z_total_N"], dtype=np.float64)
            sink_mm = np.max(np.asarray(tr["foot_max_sinkage_m"], dtype=np.float64), axis=1) * 1000.0
            pz = np.asarray(tr["root_pos_w"][:, 2], dtype=np.float64)
            s = M37RunSummary(
                case_id="H1_guided_rig",
                method="EX",
                dt_ms=dt_ms,
                dt_s=dt_s,
                duration_s=8.8,
                n_substeps_target=len(fz),
                n_substeps_completed=len(fz),
                is_finite=True,
                diverged=False,
                terminated_early=False,
                term_reason="none",
                wall_time_s=float(a1_row["wall_time_s"]),
                mean_step_us=float(a1_row["mean_step_us"]),
                max_sinkage_mm=float(np.max(sink_mm)),
                peak_force_N=float(np.max(fz)),
                min_force_N=float(np.min(fz)),
                net_impulse_Ns=float(np.sum(fz) * dt_s),
                pos_impulse_Ns=float(np.sum(np.maximum(fz, 0.0)) * dt_s),
                neg_impulse_Ns=float(np.sum(np.minimum(fz, 0.0)) * dt_s),
                final_pelvis_z_m=float(pz[-1]),
                last_0p2s_F_std_N=float(np.std(fz[np.asarray(tr["t_start_s"]) >= 8.6])),
            )
            if abs(s.peak_force_N - float(a1_row["peak_force_N"])) > 1e-4:
                raise RuntimeError(f"Reused M3.8 EX {dt_ms} ms peak mismatch")
            ver = {"matched": True, "reconstructed_from_npz": True}
            source = "reused_m38_r01"

        ev = extract_mud_cycle_events_var_dt(tr, fall_pelvis_z_m=0.35)
        ex_runs.append(s)
        ex_traces[dt_ms] = tr
        ex_events[dt_ms] = ev
        ex_provenance[f"EX_{dt_ms}"] = {
            "source": source,
            "npz_path": str(npz_path),
            "npz_sha256": _sha256_file(npz_path),
            "verification": ver,
        }

    ex_ref, ex_rel, ex_info = check_ex_ref_reliability(ex_runs)
    finest_ex_dt = float(ex_info["finest_dt_ms"])
    print(f"[M3.9 Local] H1 EX reliability: reliable={ex_rel}, finest={finest_ex_dt} ms, reason={ex_info.get('reason')}", flush=True)

    # Run WB_ADAPT at 1.25, 0.625 (h/2), 0.3125 (h/4) ms
    adapt_dts = (1.25, 0.625, 0.3125)
    adapt_runs: List[M37RunSummary] = []
    adapt_extras: Dict[float, Dict[str, Any]] = {}
    adapt_events: Dict[float, Dict[str, Any]] = {}
    adapt_ev_checks: Dict[float, Dict[str, Any]] = {}
    adapt_cycle_cmp: Dict[str, Any] = {}
    adapt_provenance: Dict[str, Any] = {}

    for dt_ms in adapt_dts:
        print(f"[M3.9 Local] Running H1_guided_rig WB_ADAPT nominal {dt_ms} ms (8.8 s)...", flush=True)
        s, tr, extra = run_wb_adapt_m39(
            case_id="H1_guided_rig",
            dt_ms=dt_ms,
            duration_s=8.8,
            control_mode="default_pd",
            init_state_fn=lambda m, d, mt: _init_default_standing(m, d, mt, pitch_rad=0.0),
            external_pelvis_wrench_state_fn=_guided_rig_wrench,
            adapt_dt_min_ms=0.15625,
        )
        _save_npz_trace(out_dir, "H1_guided_rig", "WB_ADAPT", dt_ms, tr)
        npz_path = out_dir / "traces" / "H1_guided_rig" / "WB_ADAPT" / f"{_dt_tag(dt_ms)}.npz"
        ev = extract_mud_cycle_events_var_dt(tr, fall_pelvis_z_m=0.35)
        passed_ev = bool(
            (not ev["fall_detected"])
            and ev["valid_complete_cycles"] >= 10
            and ev["all_airborne_zero_force"]
            and ev["all_history_released"]
            and ev["last_reentry_load_recovered"]
        )
        ev_reason = None if passed_ev else (
            f"fall={ev['fall_detected']},cycles={ev['valid_complete_cycles']},"
            f"air_zero={ev['all_airborne_zero_force']},hist_rel={ev['all_history_released']},"
            f"last_reentry={ev['last_reentry_load_recovered']}"
        )
        adapt_runs.append(s)
        adapt_extras[dt_ms] = extra
        adapt_events[dt_ms] = ev
        adapt_ev_checks[dt_ms] = {"passed": passed_ev, "reason": ev_reason}
        adapt_cycle_cmp[str(dt_ms)] = compare_cycles_against_ref(ev, ex_events[finest_ex_dt])
        adapt_provenance[f"WB_ADAPT_{dt_ms}"] = {
            "source": "new_m39_run",
            "npz_path": str(npz_path),
            "npz_sha256": _sha256_file(npz_path),
        }
        print(
            f"  -> WB_ADAPT {dt_ms}ms: peak={s.peak_force_N:.1f}N sink={s.max_sinkage_mm:.3f}mm "
            f"imp={s.net_impulse_Ns:.2f}Ns pz={s.final_pelvis_z_m:.5f}m cycles={ev['valid_complete_cycles']} "
            f"nonconv={s.pc_nonconverged_steps} steps={extra['n_actual_substeps']} wall={s.wall_time_s:.2f}s",
            flush=True,
        )

    gates_raw = evaluate_m37_method_sweep(
        adapt_runs,
        ex_finest_ref=ex_ref,
        ex_ref_reliable=ex_rel,
        event_checks_by_dt=adapt_ev_checks,
    )
    gates = enforce_wb_variant_iteration_gate(gates_raw, adapt_runs)
    g_map = {float(g["dt_ms"]): g for g in gates}

    rows_csv: List[Dict[str, Any]] = []
    for r in ex_runs:
        ev = ex_events[r.dt_ms]
        rows_csv.append(
            {
                "case_id": "H1_guided_rig",
                "method": "EX",
                "dt_ms": r.dt_ms,
                "source": ex_provenance[f"EX_{r.dt_ms}"]["source"],
                "valid_cycles": ev["valid_complete_cycles"],
                "fall_detected": ev["fall_detected"],
                "all_airborne_zero_force": ev["all_airborne_zero_force"],
                "all_history_released": ev["all_history_released"],
                "max_sinkage_mm": r.max_sinkage_mm,
                "peak_force_N": r.peak_force_N,
                "net_impulse_Ns": r.net_impulse_Ns,
                "neg_impulse_Ns": r.neg_impulse_Ns,
                "final_pelvis_z_m": r.final_pelvis_z_m,
                "vs_ex_sink_diff_mm": abs(r.max_sinkage_mm - ex_ref.max_sinkage_mm) if ex_ref else None,
                "vs_ex_peak_rel": abs(r.peak_force_N - ex_ref.peak_force_N) / max(abs(ex_ref.peak_force_N), 1e-9) if ex_ref else None,
                "vs_ex_net_rel": abs(r.net_impulse_Ns - ex_ref.net_impulse_Ns) / max(abs(ex_ref.net_impulse_Ns), 1e-9) if ex_ref else None,
                "vs_ex_pelvis_diff_mm": abs(r.final_pelvis_z_m - ex_ref.final_pelvis_z_m) * 1000.0 if ex_ref else None,
                "pc_nonconverged_steps": 0,
                "n_actual_substeps": r.n_substeps_completed,
                "substep_multiplier": 1.0,
                "min_dt_used_ms": r.dt_ms,
                "mean_dt_used_ms": r.dt_ms,
                "wall_time_s": r.wall_time_s,
                "wall_s_per_sim_s": r.wall_time_s / 8.8,
                "overall_verdict": "REF",
                "status_reason": "",
            }
        )
    for r in adapt_runs:
        g = g_map[r.dt_ms]
        ev = adapt_events[r.dt_ms]
        ext = adapt_extras[r.dt_ms]
        vs_ex = g.get("vs_ex_ref") or {}
        rows_csv.append(
            {
                "case_id": "H1_guided_rig",
                "method": "WB_ADAPT",
                "dt_ms": r.dt_ms,
                "source": "new_m39_run",
                "valid_cycles": ev["valid_complete_cycles"],
                "fall_detected": ev["fall_detected"],
                "all_airborne_zero_force": ev["all_airborne_zero_force"],
                "all_history_released": ev["all_history_released"],
                "max_sinkage_mm": r.max_sinkage_mm,
                "peak_force_N": r.peak_force_N,
                "net_impulse_Ns": r.net_impulse_Ns,
                "neg_impulse_Ns": r.neg_impulse_Ns,
                "final_pelvis_z_m": r.final_pelvis_z_m,
                "vs_ex_sink_diff_mm": vs_ex.get("max_sinkage_diff_mm"),
                "vs_ex_peak_rel": vs_ex.get("peak_force_rel_diff"),
                "vs_ex_net_rel": vs_ex.get("net_impulse_rel_diff"),
                "vs_ex_pelvis_diff_mm": vs_ex.get("final_pelvis_z_diff_mm"),
                "pc_nonconverged_steps": r.pc_nonconverged_steps,
                "n_actual_substeps": ext["n_actual_substeps"],
                "substep_multiplier": ext["substep_multiplier"],
                "min_dt_used_ms": ext["min_dt_used_ms"],
                "mean_dt_used_ms": ext["mean_dt_used_ms"],
                "wall_time_s": r.wall_time_s,
                "wall_s_per_sim_s": ext["wall_time_s_per_sim_s"],
                "overall_verdict": g["overall_verdict"],
                "status_reason": g["status_reason"] or "",
            }
        )

    csv_path = out_dir / "h1_8p8s_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    res = sanitize_json_value(
        {
            "case_id": "H1_guided_rig",
            "duration_s": 8.8,
            "ex_ref_check": ex_info,
            "gates_wb_adapt": gates,
            "wb_adapt_extras": {str(k): v for k, v in adapt_extras.items()},
            "wb_adapt_events": {str(k): v for k, v in adapt_events.items()},
            "ex_finest_events": ex_events[finest_ex_dt],
            "per_cycle_vs_ex_finest": adapt_cycle_cmp,
            "provenance": {**ex_provenance, **adapt_provenance},
            "rows": rows_csv,
            "csv_path": str(csv_path),
        }
    )
    (out_dir / "h1_8p8s_summary.json").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    return res


# ---------------------------------------------------------------------------
# 5. Run Case 2: F_closed_loop_2s (2.0 s)
# ---------------------------------------------------------------------------
def run_f_closed_loop_2s_verification(out_dir: Path, duration_s: float = 2.0) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(DEFAULT_CKPT_PATH, map_location="cpu", weights_only=False)
    actor = StandaloneDualActor(ckpt["model_state_dict"])

    ex_dts = [0.625, 0.3125, 0.15625, 0.078125]
    ex_runs: List[M37RunSummary] = []
    ex_events: Dict[float, Dict[str, Any]] = {}
    ex_provenance: Dict[str, Any] = {}

    def _run_ex_f(dt_ms: float) -> M37RunSummary:
        print(f"[M3.9 Local] Running F_closed_loop ({duration_s} s) EX {dt_ms} ms...", flush=True)
        s, tr = run_m37_simulation(
            M37SimConfig(f"F_closed_loop_{duration_s:g}s", "EX", dt_ms, duration_s, "closed_loop"),
            actor=actor,
            record_full_traces=True,
        )
        _save_npz_trace(out_dir, f"F_closed_loop_{duration_s:g}s", "EX", dt_ms, tr)
        npz_path = out_dir / "traces" / f"F_closed_loop_{duration_s:g}s" / "EX" / f"{_dt_tag(dt_ms)}.npz"
        ev = analyze_closed_loop_events_var_dt(tr)
        ex_runs.append(s)
        ex_events[dt_ms] = ev
        ex_provenance[f"EX_{dt_ms}"] = {
            "source": "new_m39_run",
            "npz_path": str(npz_path),
            "npz_sha256": _sha256_file(npz_path),
        }
        print(
            f"  -> EX {dt_ms}ms: peak={s.peak_force_N:.1f}N sink={s.max_sinkage_mm:.3f}mm "
            f"imp={s.net_impulse_Ns:.2f}Ns pz={s.final_pelvis_z_m:.5f}m fall={ev['fall_detected']} "
            f"wall={s.wall_time_s:.2f}s",
            flush=True,
        )
        return s

    for dt_ms in ex_dts:
        _run_ex_f(dt_ms)

    ex_ref, ex_rel, ex_info = check_ex_ref_reliability(ex_runs)
    print(f"[M3.9 Local] F {duration_s}s EX reliability (to 0.078125ms): reliable={ex_rel}, reason={ex_info.get('reason')}", flush=True)
    if not ex_rel:
        _run_ex_f(0.0390625)
        ex_ref, ex_rel, ex_info = check_ex_ref_reliability(ex_runs)
        print(f"[M3.9 Local] F {duration_s}s EX reliability (to 0.0390625ms): reliable={ex_rel}, reason={ex_info.get('reason')}", flush=True)

    adapt_dts = (1.25, 0.625, 0.3125)
    adapt_runs: List[M37RunSummary] = []
    adapt_extras: Dict[float, Dict[str, Any]] = {}
    adapt_events: Dict[float, Dict[str, Any]] = {}
    adapt_ev_checks: Dict[float, Dict[str, Any]] = {}
    adapt_provenance: Dict[str, Any] = {}

    for dt_ms in adapt_dts:
        print(f"[M3.9 Local] Running F_closed_loop ({duration_s} s) WB_ADAPT nominal {dt_ms} ms...", flush=True)
        s, tr, extra = run_wb_adapt_m39(
            case_id=f"F_closed_loop_{duration_s:g}s",
            dt_ms=dt_ms,
            duration_s=duration_s,
            control_mode="closed_loop",
            actor=actor,
            adapt_dt_min_ms=0.15625,
        )
        _save_npz_trace(out_dir, f"F_closed_loop_{duration_s:g}s", "WB_ADAPT", dt_ms, tr)
        npz_path = out_dir / "traces" / f"F_closed_loop_{duration_s:g}s" / "WB_ADAPT" / f"{_dt_tag(dt_ms)}.npz"
        ev = analyze_closed_loop_events_var_dt(tr)
        adapt_runs.append(s)
        adapt_extras[dt_ms] = extra
        adapt_events[dt_ms] = ev
        adapt_ev_checks[dt_ms] = {"passed": ev["event_passed"], "reason": ev["event_reason"]}
        adapt_provenance[f"WB_ADAPT_{dt_ms}"] = {
            "source": "new_m39_run",
            "npz_path": str(npz_path),
            "npz_sha256": _sha256_file(npz_path),
        }
        print(
            f"  -> WB_ADAPT {dt_ms}ms: peak={s.peak_force_N:.1f}N sink={s.max_sinkage_mm:.3f}mm "
            f"imp={s.net_impulse_Ns:.2f}Ns pz={s.final_pelvis_z_m:.5f}m fall={ev['fall_detected']} "
            f"nonconv={s.pc_nonconverged_steps} steps={extra['n_actual_substeps']} wall={s.wall_time_s:.2f}s",
            flush=True,
        )

    gates_raw = evaluate_m37_method_sweep(
        adapt_runs,
        ex_finest_ref=ex_ref,
        ex_ref_reliable=ex_rel,
        event_checks_by_dt=adapt_ev_checks,
    )
    gates = enforce_wb_variant_iteration_gate(gates_raw, adapt_runs)
    g_map = {float(g["dt_ms"]): g for g in gates}

    rows_csv: List[Dict[str, Any]] = []
    for r in ex_runs:
        ev = ex_events[r.dt_ms]
        rows_csv.append(
            {
                "case_id": f"F_closed_loop_{duration_s:g}s",
                "method": "EX",
                "dt_ms": r.dt_ms,
                "fall_detected": ev["fall_detected"],
                "fall_time_s": ev["fall_time_s"],
                "left_touchdowns": ev["per_foot"]["left"]["n_touchdowns"],
                "right_touchdowns": ev["per_foot"]["right"]["n_touchdowns"],
                "max_sinkage_mm": r.max_sinkage_mm,
                "peak_force_N": r.peak_force_N,
                "net_impulse_Ns": r.net_impulse_Ns,
                "neg_impulse_Ns": r.neg_impulse_Ns,
                "final_pelvis_z_m": r.final_pelvis_z_m,
                "vs_ex_sink_diff_mm": abs(r.max_sinkage_mm - ex_ref.max_sinkage_mm) if ex_ref else None,
                "vs_ex_peak_rel": abs(r.peak_force_N - ex_ref.peak_force_N) / max(abs(ex_ref.peak_force_N), 1e-9) if ex_ref else None,
                "vs_ex_net_rel": abs(r.net_impulse_Ns - ex_ref.net_impulse_Ns) / max(abs(ex_ref.net_impulse_Ns), 1e-9) if ex_ref else None,
                "vs_ex_pelvis_diff_mm": abs(r.final_pelvis_z_m - ex_ref.final_pelvis_z_m) * 1000.0 if ex_ref else None,
                "pc_nonconverged_steps": 0,
                "n_actual_substeps": r.n_substeps_completed,
                "substep_multiplier": 1.0,
                "min_dt_used_ms": r.dt_ms,
                "mean_dt_used_ms": r.dt_ms,
                "wall_time_s": r.wall_time_s,
                "wall_s_per_sim_s": r.wall_time_s / duration_s,
                "overall_verdict": "REF",
                "status_reason": "",
            }
        )
    for r in adapt_runs:
        g = g_map[r.dt_ms]
        ev = adapt_events[r.dt_ms]
        ext = adapt_extras[r.dt_ms]
        vs_ex = g.get("vs_ex_ref") or {}
        rows_csv.append(
            {
                "case_id": f"F_closed_loop_{duration_s:g}s",
                "method": "WB_ADAPT",
                "dt_ms": r.dt_ms,
                "fall_detected": ev["fall_detected"],
                "fall_time_s": ev["fall_time_s"],
                "left_touchdowns": ev["per_foot"]["left"]["n_touchdowns"],
                "right_touchdowns": ev["per_foot"]["right"]["n_touchdowns"],
                "max_sinkage_mm": r.max_sinkage_mm,
                "peak_force_N": r.peak_force_N,
                "net_impulse_Ns": r.net_impulse_Ns,
                "neg_impulse_Ns": r.neg_impulse_Ns,
                "final_pelvis_z_m": r.final_pelvis_z_m,
                "vs_ex_sink_diff_mm": vs_ex.get("max_sinkage_diff_mm"),
                "vs_ex_peak_rel": vs_ex.get("peak_force_rel_diff"),
                "vs_ex_net_rel": vs_ex.get("net_impulse_rel_diff"),
                "vs_ex_pelvis_diff_mm": vs_ex.get("final_pelvis_z_diff_mm"),
                "pc_nonconverged_steps": r.pc_nonconverged_steps,
                "n_actual_substeps": ext["n_actual_substeps"],
                "substep_multiplier": ext["substep_multiplier"],
                "min_dt_used_ms": ext["min_dt_used_ms"],
                "mean_dt_used_ms": ext["mean_dt_used_ms"],
                "wall_time_s": r.wall_time_s,
                "wall_s_per_sim_s": ext["wall_time_s_per_sim_s"],
                "overall_verdict": g["overall_verdict"],
                "status_reason": g["status_reason"] or "",
            }
        )

    csv_path = out_dir / f"f_closed_loop_{duration_s:g}s_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    res = sanitize_json_value(
        {
            "case_id": f"F_closed_loop_{duration_s:g}s",
            "duration_s": duration_s,
            "ex_ref_check": ex_info,
            "gates_wb_adapt": gates,
            "wb_adapt_extras": {str(k): v for k, v in adapt_extras.items()},
            "wb_adapt_events": {str(k): v for k, v in adapt_events.items()},
            "ex_events": {str(k): v for k, v in ex_events.items()},
            "provenance": {**ex_provenance, **adapt_provenance},
            "rows": rows_csv,
            "csv_path": str(csv_path),
        }
    )
    (out_dir / f"f_closed_loop_{duration_s:g}s_summary.json").write_text(
        json.dumps(res, indent=2, allow_nan=False), encoding="utf-8"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="M3.9 Part 1: Local CPU WB_ADAPT verification (H1 8.8s + F >= 2s).")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["H1", "F"], choices=["H1", "F"])
    parser.add_argument("--f-duration", type=float, default=2.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}
    if "H1" in args.cases:
        results["H1_8p8s"] = run_h1_8p8s_verification(args.out_dir / "h1_8p8s")
    if "F" in args.cases:
        results["F_closed_loop"] = run_f_closed_loop_2s_verification(args.out_dir / "f_closed_loop_2s", duration_s=args.f_duration)

    (args.out_dir / "local_cpu_summary.json").write_text(
        json.dumps(sanitize_json_value(results), indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"[M3.9 Local] Complete! Summary saved to {args.out_dir / 'local_cpu_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
