"""M3.7 A-H experiment matrix for whole-body semi-implicit MuJoCo mud verification.

Three methods compared on identical W25 raw D4-A parameters (no hard bottom, no rigid ground):
  - EX   : Raw explicit D4-A viscous force
  - EQ06 : E4/E5 0.6 kg engineering viscous approximation (control only)
  - WB   : Whole-body coupled semi-implicit linear viscous solver (M3.6 + MuJoCo implicitfast)
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
import torch

from mud_CPU_env.exp_d_mujoco import (
    DEFAULT_CKPT_PATH,
    DEFAULT_M3_CONTROL_NPZ,
    DEFAULT_META_PATH,
    DEFAULT_XML_PATH,
    StandaloneDualActor,
    check_archived_policy_replay_parity,
)
from mud_CPU_env.m37_coupling import M37RunSummary, M37SimConfig, M37_DT_MS_ALL, run_m37_simulation
from mud_CPU_env.m37_gates import check_ex_ref_reliability, compare_two_m37_runs, evaluate_m37_method_sweep
from mud_CPU_env.metrics import sanitize_json_value

REPO_ROOT = Path(__file__).resolve().parents[2]
M35_D_REVIEW_METRICS = REPO_ROOT / "runs/g1_mud/m35_ace25f/d_review/d1_d2_metrics.csv"


def _init_default_standing(model: mujoco.MjModel, data: mujoco.MjData, meta: Dict[str, Any], pitch_rad: float = 0.0) -> None:
    isaac_to_mj = np.asarray(meta["isaac_to_mj"], dtype=np.int64)
    q_def = np.asarray(meta["default_joint_pos_isaac"], dtype=np.float64)
    mujoco.mj_resetData(model, data)
    data.xfrc_applied[:] = 0.0
    data.qpos[:3] = meta["init_root_pos"]
    data.qpos[3:7] = [math.cos(0.5 * pitch_rad), 0.0, math.sin(0.5 * pitch_rad), 0.0]
    for i_isaac, i_mj in enumerate(isaac_to_mj):
        data.qpos[7 + int(i_mj)] = float(q_def[i_isaac])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    mujoco.mj_subtreeVel(model, data)


def _make_single_foot_eccentric_init(stance_side: str) -> Callable[[mujoco.MjModel, mujoco.MjData, Dict[str, Any]], None]:
    """Free whole-body single-foot eccentric stance (never clamps airborne foot)."""
    if stance_side not in ("left", "right"):
        raise ValueError(f"Unknown stance_side: {stance_side!r}")

    def _init(model: mujoco.MjModel, data: mujoco.MjData, meta: Dict[str, Any]) -> None:
        _init_default_standing(model, data, meta, pitch_rad=0.0)
        isaac_to_mj = np.asarray(meta["isaac_to_mj"], dtype=np.int64)
        # Lift swing leg cleanly above mud; tilt stance ankle for eccentric toe/outer-edge loading
        if stance_side == "left":
            data.qpos[7 + int(isaac_to_mj[1])] -= 0.35   # right_hip_pitch
            data.qpos[7 + int(isaac_to_mj[12])] += 0.55  # right_knee
            data.qpos[7 + int(isaac_to_mj[15])] += 0.06  # left_ankle_pitch (toe down)
            data.qpos[7 + int(isaac_to_mj[19])] += 0.04  # left_ankle_roll
        else:
            data.qpos[7 + int(isaac_to_mj[0])] -= 0.35   # left_hip_pitch
            data.qpos[7 + int(isaac_to_mj[11])] += 0.55  # left_knee
            data.qpos[7 + int(isaac_to_mj[16])] += 0.06  # right_ankle_pitch (toe down)
            data.qpos[7 + int(isaac_to_mj[20])] -= 0.04  # right_ankle_roll (mirror)
        mujoco.mj_forward(model, data)
        mujoco.mj_subtreeVel(model, data)

    return _init


def _make_single_foot_targets(stance_side: str, meta: Dict[str, Any]) -> Callable[[int, float], Tuple[np.ndarray, None, None]]:
    q_tgt = np.asarray(meta["default_joint_pos_isaac"], dtype=np.float64).copy()
    if stance_side == "left":
        q_tgt[1] -= 0.35
        q_tgt[12] += 0.55
        q_tgt[15] += 0.06
        q_tgt[19] += 0.04
    else:
        q_tgt[0] -= 0.35
        q_tgt[11] += 0.55
        q_tgt[16] += 0.06
        q_tgt[20] -= 0.04

    def _fn(_cstep: int, _t: float) -> Tuple[np.ndarray, None, None]:
        return q_tgt, None, None

    return _fn


def _pelvis_pullout_reentry_wrench(t: float, period_s: float = 0.80) -> np.ndarray:
    """Smooth periodic vertical pelvis external force [N] producing push -> hold -> pullout -> airborne -> reentry."""
    tau = t % period_s
    fz = 0.0
    if tau < 0.25:
        fz = -150.0 * (math.sin(math.pi * tau / 0.25) ** 2)
    elif tau < 0.55:
        fz = +650.0 * (math.sin(math.pi * (tau - 0.25) / 0.30) ** 2)
    else:
        fz = -200.0 * (math.sin(math.pi * (tau - 0.55) / 0.25) ** 2)
    return np.array([0.0, 0.0, fz, 0.0, 0.0, 0.0], dtype=np.float64)


def _save_npz_trace(out_dir: Path, case_id: str, method: str, dt_ms: float, tr: Dict[str, np.ndarray]) -> None:
    if not tr:
        return
    sub = out_dir / "traces" / case_id / method
    sub.mkdir(parents=True, exist_ok=True)
    tag = f"{dt_ms:g}ms".replace(".", "p")
    np.savez_compressed(sub / f"dt_{tag}.npz", dt_ms=np.float64(dt_ms), **tr)


def _check_ex_ref_reliability(ex_runs: Sequence[M37RunSummary]) -> Tuple[Optional[M37RunSummary], bool, Dict[str, Any]]:
    """Delegate to strict R1 check_ex_ref_reliability (adjacent halving + valid + same case/window + 4 gates)."""
    return check_ex_ref_reliability(ex_runs)


def run_exp_a(out_dir: Path, actor: StandaloneDualActor) -> Dict[str, Any]:
    """A: No-mud degeneracy (D0 20 ms) and M3.5 EX D1/D2 reproduction check."""
    d0_checks = []
    for dt_ms in (5.0, 0.625, 0.078125):
        s_no, tr_no = run_m37_simulation(M37SimConfig("A_D0", "NOMUD", dt_ms, 0.02, "fixed_actions"))
        s_ex, tr_ex = run_m37_simulation(M37SimConfig("A_D0", "EX", dt_ms, 0.02, "fixed_actions"))
        s_wb, tr_wb = run_m37_simulation(M37SimConfig("A_D0", "WB", dt_ms, 0.02, "fixed_actions"))
        d0_checks.append(
            {
                "dt_ms": dt_ms,
                "wb_vs_nomud_root_diff_m": float(np.max(np.abs(tr_wb["root_pos_w"] - tr_no["root_pos_w"]))),
                "wb_vs_nomud_foot_diff_m": float(np.max(np.abs(tr_wb["foot_link_pos_w"] - tr_no["foot_link_pos_w"]))),
                "ex_vs_nomud_foot_diff_m": float(np.max(np.abs(tr_ex["foot_link_pos_w"] - tr_no["foot_link_pos_w"]))),
                "wb_first_20ms_max_F_N": s_wb.first_20ms_max_mud_force_N,
            }
        )

    # Load M3.5 d_review metrics for exact comparison
    m35_ref: Dict[Tuple[str, float], Dict[str, float]] = {}
    with M35_D_REVIEW_METRICS.open("r", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            m35_ref[(row["mode"], float(row["dt_ms"]))] = {
                "max_sinkage_mm": float(row["max_sinkage_mm"]),
                "peak_force_N": float(row["peak_force_N"]),
                "net_impulse_Ns": float(row["net_impulse_Ns"]),
                "final_pelvis_z_m": float(row["final_pelvis_z_m"]),
            }

    m35_repro = []
    for mode_m35, ctrl_mode in (("D1_fixed_action_mud", "fixed_actions"), ("D2_closed_loop_mud", "closed_loop")):
        for dt_ms in (5.0, 0.625, 0.078125):
            s_ex, _ = run_m37_simulation(
                M37SimConfig(f"A_repro_{mode_m35}", "EX", dt_ms, 0.40, ctrl_mode),
                actor=actor if ctrl_mode == "closed_loop" else None,
                record_full_traces=False,
            )
            ref = m35_ref[(mode_m35, dt_ms)]
            m35_repro.append(
                {
                    "mode": mode_m35,
                    "dt_ms": dt_ms,
                    "sink_diff_mm": abs(s_ex.max_sinkage_mm - ref["max_sinkage_mm"]),
                    "peak_diff_N": abs(s_ex.peak_force_N - ref["peak_force_N"]),
                    "net_imp_diff_Ns": abs(s_ex.net_impulse_Ns - ref["net_impulse_Ns"]),
                    "pelvis_diff_mm": abs(s_ex.final_pelvis_z_m - ref["final_pelvis_z_m"]) * 1000.0,
                    "max_decomp_err_N": s_ex.max_decomp_err_N,
                }
            )

    policy_parity = check_archived_policy_replay_parity(DEFAULT_M3_CONTROL_NPZ, DEFAULT_CKPT_PATH, n_steps=20)
    return sanitize_json_value({"d0_degeneracy": d0_checks, "m35_ex_reproduction": m35_repro, "policy_parity_20steps": policy_parity})


def _run_sweep_case(
    case_id: str,
    methods: Sequence[str],
    dt_ms_list: Sequence[float],
    duration_s: float,
    control_mode: str,
    out_dir: Path,
    init_state_fn: Optional[Callable[[mujoco.MjModel, mujoco.MjData, Dict[str, Any]], None]] = None,
    external_pelvis_wrench_fn: Optional[Callable[[float], np.ndarray]] = None,
    custom_targets_fn: Optional[Callable[[int, float], Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]] = None,
    actor: Optional[StandaloneDualActor] = None,
    save_trace_dts: Sequence[float] = (5.0, 1.25, 0.625, 0.078125),
) -> Dict[str, Any]:
    by_method: Dict[str, List[M37RunSummary]] = {}
    for method in methods:
        runs: List[M37RunSummary] = []
        for dt_ms in dt_ms_list:
            rec = dt_ms in save_trace_dts
            s, tr = run_m37_simulation(
                M37SimConfig(case_id=case_id, method=method, dt_ms=dt_ms, duration_s=duration_s, control_mode=control_mode),
                init_state_fn=init_state_fn,
                external_pelvis_wrench_fn=external_pelvis_wrench_fn,
                custom_targets_fn=custom_targets_fn,
                actor=actor,
                record_full_traces=rec,
            )
            runs.append(s)
            if rec:
                _save_npz_trace(out_dir, case_id, method, dt_ms, tr)
        by_method[method] = runs

    ex_ref, ex_rel, ex_info = _check_ex_ref_reliability(by_method.get("EX", []))
    gates_by_method: Dict[str, List[Dict[str, Any]]] = {}
    for method, runs in by_method.items():
        gates_by_method[method] = evaluate_m37_method_sweep(runs, ex_finest_ref=ex_ref, ex_ref_reliable=ex_rel)

    return sanitize_json_value(
        {
            "case_id": case_id,
            "ex_ref_check": ex_info,
            "runs": {m: [r.to_dict() for r in rs] for m, rs in by_method.items()},
            "gates": gates_by_method,
        }
    )


def run_exp_b(out_dir: Path, dt_ms_list: Sequence[float] = M37_DT_MS_ALL) -> Dict[str, Any]:
    """B: Dual-foot static standing (default PD, 0.40 s, 3 methods x 8 dt)."""
    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    data = mujoco.MjData(model)
    _init_default_standing(model, data, meta, pitch_rad=0.0)
    left_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"))
    init_clearance_mm = float((data.xpos[left_bid, 2] - 0.034424) * 1000.0)
    res = _run_sweep_case(
        "B_static_dual",
        ("EX", "EQ06", "WB"),
        dt_ms_list,
        0.40,
        "default_pd",
        out_dir,
        init_state_fn=lambda m, d, mt: _init_default_standing(m, d, mt, pitch_rad=0.0),
    )
    res["initial_sole_clearance_mm"] = init_clearance_mm
    return sanitize_json_value(res)


def run_exp_c(out_dir: Path, dt_ms_list: Sequence[float] = (5.0, 2.5, 1.25, 0.625, 0.3125, 0.15625, 0.078125)) -> Dict[str, Any]:
    """C: Single-foot eccentric load, left/right mirror (free whole body, 0.40 s)."""
    meta = json.loads(DEFAULT_META_PATH.read_text(encoding="utf-8"))
    left = _run_sweep_case(
        "C_eccentric_left",
        ("EX", "EQ06", "WB"),
        dt_ms_list,
        0.40,
        "custom_targets",
        out_dir,
        init_state_fn=_make_single_foot_eccentric_init("left"),
        custom_targets_fn=_make_single_foot_targets("left", meta),
    )
    right = _run_sweep_case(
        "C_eccentric_right",
        ("EX", "EQ06", "WB"),
        dt_ms_list,
        0.40,
        "custom_targets",
        out_dir,
        init_state_fn=_make_single_foot_eccentric_init("right"),
        custom_targets_fn=_make_single_foot_targets("right", meta),
    )
    # Mirror symmetry check between left and right at each method/dt
    mirror_diffs = []
    for m in ("EX", "EQ06", "WB"):
        for rl, rr in zip(left["runs"][m], right["runs"][m]):
            if rl["is_finite"] and rr["is_finite"]:
                mirror_diffs.append(
                    {
                        "method": m,
                        "dt_ms": rl["dt_ms"],
                        "sink_diff_mm": abs(rl["max_sinkage_mm"] - rr["max_sinkage_mm"]),
                        "peak_diff_N": abs(rl["peak_force_N"] - rr["peak_force_N"]),
                    }
                )
    return sanitize_json_value({"left": left, "right": right, "mirror_diffs": mirror_diffs})


def run_exp_d(out_dir: Path, dt_ms_list: Sequence[float] = (5.0, 2.5, 1.25, 0.625, 0.3125, 0.15625, 0.078125)) -> Dict[str, Any]:
    """D: Pitch perturbation (±1e-6 rad and ±1e-3 rad paired against 0 rad symmetric baseline)."""
    perts = [
        ("D_pert_0", 0.0, dt_ms_list),
        ("D_pert_pos1e6", +1e-6, dt_ms_list),
        ("D_pert_neg1e6", -1e-6, (5.0, 1.25, 0.625, 0.15625)),
        ("D_pert_pos1e3", +1e-3, dt_ms_list),
        ("D_pert_neg1e3", -1e-3, (5.0, 1.25, 0.625, 0.15625)),
    ]
    out: Dict[str, Any] = {}
    for cid, ang, dts in perts:
        out[cid] = _run_sweep_case(
            cid,
            ("EX", "EQ06", "WB"),
            dts,
            0.40,
            "default_pd",
            out_dir,
            init_state_fn=lambda m, d, mt, a=ang: _init_default_standing(m, d, mt, pitch_rad=a),
            save_trace_dts=(5.0, 0.625),
        )
    return sanitize_json_value(out)


def run_exp_e(out_dir: Path, dt_ms_list: Sequence[float] = M37_DT_MS_ALL) -> Dict[str, Any]:
    """E: Fixed M3 20 actions (0.40 s, archived init state, 3 methods x 8 dt)."""
    return _run_sweep_case("E_fixed_actions", ("EX", "EQ06", "WB"), dt_ms_list, 0.40, "fixed_actions", out_dir)


def run_exp_f(out_dir: Path, actor: StandaloneDualActor, dt_ms_list: Sequence[float] = M37_DT_MS_ALL) -> Dict[str, Any]:
    """F: Closed-loop Exp09 CPU policy (0.40 s, live obs & 5-frame FIFO, 3 methods x 8 dt)."""
    return _run_sweep_case("F_closed_loop", ("EX", "EQ06", "WB"), dt_ms_list, 0.40, "closed_loop", out_dir, actor=actor)


def run_exp_g(out_dir: Path, dt_ms_list: Sequence[float] = (5.0, 2.5, 1.25, 0.625, 0.3125, 0.15625, 0.078125)) -> Dict[str, Any]:
    """G: Push-hold-pullout-airborne-reentry (0.80 s, default PD + smooth vertical pelvis cycle)."""
    return _run_sweep_case(
        "G_pullout_reentry",
        ("EX", "EQ06", "WB"),
        dt_ms_list,
        0.80,
        "default_pd",
        out_dir,
        init_state_fn=lambda m, d, mt: _init_default_standing(m, d, mt, pitch_rad=0.0),
        external_pelvis_wrench_fn=lambda t: _pelvis_pullout_reentry_wrench(t, 0.80),
        save_trace_dts=(5.0, 1.25, 0.625, 0.078125),
    )


def run_exp_h(out_dir: Path, actor: StandaloneDualActor, quick: bool = False) -> Dict[str, Any]:
    """H: Repeated cyclic loading (10 cycles = 8.0 s) + Extended old-policy replay (up to 8.0 s or fall)."""
    dur_h1 = 2.40 if quick else 8.00  # 3 cycles in quick mode, 10 full cycles in full mode
    n_cycles = int(round(dur_h1 / 0.80))
    h1_specs = [("WB", 5.0), ("WB", 2.5), ("WB", 1.25), ("WB", 0.625), ("EQ06", 0.625), ("EX", 0.625)]
    if not quick:
        h1_specs.append(("EX", 0.3125))
    h1_runs = []
    for method, dt_ms in h1_specs:
        s, tr = run_m37_simulation(
            M37SimConfig("H1_cyclic_10x", method, dt_ms, dur_h1, "default_pd"),
            init_state_fn=lambda m, d, mt: _init_default_standing(m, d, mt, pitch_rad=0.0),
            external_pelvis_wrench_fn=lambda t: _pelvis_pullout_reentry_wrench(t, 0.80),
            record_full_traces=True,
        )
        _save_npz_trace(out_dir, "H1_cyclic_10x", method, dt_ms, tr)
        # Cycle-by-cycle drift (cycle 2 vs final cycle)
        cycle_peaks = []
        cycle_sinks = []
        if s.is_valid():
            dt_s = dt_ms * 1e-3
            spc = int(round(0.80 / dt_s))
            for cyc in range(n_cycles):
                sl = slice(cyc * spc, (cyc + 1) * spc)
                cycle_peaks.append(float(np.max(tr["F_mud_z_total_N"][sl])))
                cycle_sinks.append(float(np.max(tr["foot_max_sinkage_m"][sl]) * 1000.0))
        d = s.to_dict()
        d["n_cycles"] = n_cycles
        d["cycle_peaks_N"] = cycle_peaks
        d["cycle_max_sinkage_mm"] = cycle_sinks
        d["cycle_drift_sink_mm"] = (abs(cycle_sinks[-1] - cycle_sinks[1]) if len(cycle_sinks) >= 2 else None)
        d["cycle_drift_peak_N"] = (abs(cycle_peaks[-1] - cycle_peaks[1]) if len(cycle_peaks) >= 2 else None)
        h1_runs.append(d)

    # H2: Extended Exp09 policy replay up to 8.0 s (or explicit fall pelvis_z < 0.35 m)
    dur_h2 = 2.00 if quick else 8.00
    h2_specs = [("WB", 2.5), ("WB", 1.25), ("WB", 0.625), ("EQ06", 0.625), ("EX", 0.625)]
    if not quick:
        h2_specs.append(("EX", 0.3125))
    h2_runs = []
    for method, dt_ms in h2_specs:
        s, tr = run_m37_simulation(
            M37SimConfig("H2_policy_extended", method, dt_ms, dur_h2, "closed_loop", fall_pelvis_z_m=0.35),
            actor=actor,
            record_full_traces=True,
        )
        _save_npz_trace(out_dir, "H2_policy_extended", method, dt_ms, tr)
        d = s.to_dict()
        d["survived_s"] = float(s.n_substeps_completed * s.dt_s)
        h2_runs.append(d)

    return sanitize_json_value({"H1_cyclic": h1_runs, "H2_policy_extended": h2_runs})
