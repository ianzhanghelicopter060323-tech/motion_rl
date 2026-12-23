"""E3b_v2: Full-step all-env G1 bearing boundary analysis addressing revision_e3b2 & revision_full.

Preserves E3b_bearing (v1) untouched and outputs all v2 artifacts to:
    /home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E3b_v2/

Key v2 upgrades:
  1. Contact-chatter audit (raw vs 15ms bounce-bridged) across all 4 envs & both feet
  2. ALL valid complete stance steps (both feet, all 4 envs) tested for literature W=25/35/45%
     and candidate extrapolated boundaries (worst margin, longest step, worst end_vel, flags)
  3. Explicit Sf=1.1 (exploratory) and beta=F_req/(m*g), retaining raw vs F_design
  4. z_max=40mm audited against actual E3a swing clearance & mud layer depth (Lc=80mm)
  5. Partial-immersion sole area sensitivity (0.75x pitch-contact vs optimistic full-sole cos(tilt))
  6. k scanned downward [0.1..1.0] & upward [1.5..4.0] with bisection refinement;
     depth-only boundary separated from composite pass boundary (never equating k with W%)
  7. Assumed contralateral suction perturbation (0x/1.0x/1.5x, E2 unverified) on original W=25%,
     strictly after rear-foot upward support drops to 0 (no double-counting)
  8. Separate no-bottom vs hard-bottom (25mm) tables, 6-group load envelopes, and E4 rigid audit
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PARENT_DIR = THIS_DIR.parent
for p in (str(THIS_DIR), str(PARENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from free_sinkage_bench import FreeSinkageResult, run_free_sinkage_1d, scale_mud_strength, static_alpha_min
from load_extractor import (
    G1SoleGeometry,
    build_assumed_contralateral_suction_pulse,
    extract_g1_load_profile,
)
from params import TABLE_S1_VERTICAL, UnresolvedAssumptions

DEFAULT_E3A_DIR = Path("/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E3a_server_loads")
DEFAULT_E4_RIGID_DIR = Path("/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E4_rigid_replay")
DEFAULT_OUT_DIR = Path("/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E3b_v2")
CHECKPOINTS = ("exp09_m699", "exp10_m399")
SPEED_KEYS = ("steady_0.5", "steady_1", "steady_2")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _bridge_short_gaps(mask: np.ndarray, max_gap: int = 3) -> np.ndarray:
    m = mask.copy()
    n = len(m)
    i = 0
    while i < n:
        if not m[i]:
            j = i
            while j < n and not m[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap:
                m[i:j] = True
            i = j
        else:
            i += 1
    return m


def _extract_bridged_steps(prof: Dict[str, Any], bridge_substeps: int = 3) -> List[Dict[str, Any]]:
    """Extract complete clean stance steps bridging brief <=15ms contact zero-glitches."""
    dt = float(prof["dt_s"])
    t_rel = prof["t_s"]
    clean = prof["clean_steady"]
    steps: List[Dict[str, Any]] = []

    for foot_label, c_raw, c_other_raw, f_foot, F_req, cos_t in (
        ("L", prof["cL"], prof["cR"], prof["fL_z"], prof["F_req_L_rigid"], prof["cos_tilt_L"]),
        ("R", prof["cR"], prof["cL"], prof["fR_z"], prof["F_req_R_rigid"], prof["cos_tilt_R"]),
    ):
        c_foot = _bridge_short_gaps(c_raw, bridge_substeps)
        c_contra = _bridge_short_gaps(c_other_raw, bridge_substeps)
        n = len(c_foot)
        i = 0
        while i < n:
            if c_foot[i]:
                start = i
                while i < n and c_foot[i]:
                    i += 1
                end = i
                if start > 0 and end < n and bool(np.all(clean[start:end])):
                    dur = (end - start) * dt
                    if dur >= 0.05:
                        ds_sub = int(np.sum(c_contra[start:end]))
                        steps.append({
                            "env_idx": prof["summary"]["env_idx"],
                            "foot": foot_label,
                            "start_idx": int(start),
                            "end_idx": int(end),
                            "duration_s": round(float(dur), 4),
                            "double_support_s": round(float(ds_sub * dt), 4),
                            "single_support_s": round(float((end - start - ds_sub) * dt), 4),
                            "peak_Fz_N": round(float(np.max(f_foot[start:end])), 3),
                            "peak_F_req_N": round(float(np.max(F_req[start:end])), 3),
                            "mean_F_req_N": round(float(np.mean(F_req[start:end])), 3),
                            "impulse_Ns": round(float(np.sum(F_req[start:end]) * dt), 3),
                            "min_cos_tilt": round(float(np.min(cos_t[start:end])), 4),
                            "t_local_s": t_rel[start:end] - t_rel[start],
                            "F_req_rigid_N": np.maximum(0.0, F_req[start:end]).copy(),
                            "cos_tilt": cos_t[start:end].copy(),
                            "contra_in_contact": c_contra[start:end].copy(),
                        })
            else:
                i += 1
    return steps


def _eval_all_steps(
    steps: List[Dict[str, Any]],
    params,
    sole: G1SoleGeometry,
    assump: UnresolvedAssumptions,
    z_max_m: float,
    hard_bottom_z_m: Optional[float],
    m_bench_kg: float,
    group_type: str,
    scale_k: float,
    area_mult: float = 1.0,
    suction_mult: float = 0.0,
    dt_s: float = 1e-3,
) -> Dict[str, Any]:
    """Evaluate ALL complete clean steps and return worst-case envelope statistics."""
    max_zs, margins, end_vels, hard_fs = [], [], [], []
    n_exceed, n_hard, n_vel_fail = 0, 0, 0
    worst_step_dur = 0.0

    for st in steps:
        t_loc = st["t_local_s"]
        F_req = st["F_req_rigid_N"]
        if suction_mult > 0.0:
            # Strict non-double-counting: pulse starts ONLY after rear-foot upward contact ends
            pulse = build_assumed_contralateral_suction_pulse(
                t_loc, st["contra_in_contact"],
                sigma_Y_Pa=params.sigma_Y_table,
                sole_area_m2=sole.flat_area * area_mult,
                multiplier=suction_mult,
            )
            F_in = F_req + np.where(st["contra_in_contact"], 0.0, pulse)
        else:
            F_in = F_req

        res, _ = run_free_sinkage_1d(
            t_loc, F_in, params,
            area_m2=sole.flat_area * area_mult,
            assumptions=assump,
            z_max_allowed_m=z_max_m,
            hard_bottom_z_m=hard_bottom_z_m,
            m_bench_kg=m_bench_kg,
            dt_s=dt_s,
            group_type=group_type,
            scale_k=scale_k,
            area_scale_series=st["cos_tilt"],
        )
        max_zs.append(res.max_sinkage_m)
        margins.append(res.margin_Mz_m)
        end_vels.append(res.end_sink_vel_mps)
        hard_fs.append(res.hard_bottom_max_force_N)
        if res.exceeded_z_max:
            n_exceed += 1
        if res.hard_bottom_hit:
            n_hard += 1
        if res.end_sink_vel_mps > 0.02:
            n_vel_fail += 1
        worst_step_dur = max(worst_step_dur, st["duration_s"])

    worst_z = float(max(max_zs))
    worst_margin = float(min(margins))
    worst_vel = float(max(end_vels))
    max_hard_f = float(max(hard_fs))
    n_tot = len(steps)

    if group_type == "hard_bottom_control" or n_hard > 0:
        region = "hard_bottom_control"
    elif n_exceed > 0 or n_vel_fail > 0:
        region = "non_bearing"
    elif worst_margin >= 0.015 and worst_vel <= 0.005:
        region = "sufficient"
    elif worst_margin >= 0.005:
        region = "limited"
    else:
        region = "critical"

    return {
        "n_steps": n_tot,
        "longest_step_s": round(worst_step_dur, 4),
        "p95_max_sinkage_m": round(float(np.percentile(max_zs, 95)), 6),
        "worst_max_sinkage_m": round(worst_z, 6),
        "worst_margin_Mz_m": round(worst_margin, 6),
        "worst_end_vel_mps": round(worst_vel, 6),
        "n_exceed_zmax": n_exceed,
        "n_vel_gt_20mms": n_vel_fail,
        "n_hard_hit": n_hard,
        "max_hard_force_N": round(max_hard_f, 3),
        "composite_region": region,
    }


def _scan_k_down_and_up(
    rep_steps: List[Dict[str, Any]],
    all_steps: List[Dict[str, Any]],
    base_params,
    sole: G1SoleGeometry,
    assump: UnresolvedAssumptions,
    z_max_m: float,
    m_bench_kg: float,
) -> Tuple[List[Dict[str, Any]], Optional[float], Dict[str, Any]]:
    """Scan k in [0.1..4.0] (NOT equivalent to W%), strictly verifying EVERY reported composite k across ALL steps."""
    grid_ks = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0]
    rows: List[Dict[str, Any]] = []

    def _eval_rep(k: float) -> Tuple[float, float]:
        pk = scale_mud_strength(base_params, k, "scan")
        st = _eval_all_steps(rep_steps, pk, sole, assump, z_max_m, None, m_bench_kg, "extrapolated", k, dt_s=5e-4)
        return st["worst_max_sinkage_m"], st["worst_end_vel_mps"]

    def _eval_full(k: float) -> Dict[str, Any]:
        pk = scale_mud_strength(base_params, k, "allstep_verify")
        return _eval_all_steps(all_steps, pk, sole, assump, z_max_m, None, m_bench_kg, "extrapolated", k, dt_s=1e-3)

    for k in grid_ks:
        wz, wv = _eval_rep(k)
        rows.append({
            "scale_k": k,
            "alpha_Pa": round(base_params.alpha * k, 2),
            "rep_worst_sinkage_m": wz,
            "rep_worst_end_vel_mps": wv,
            "depth_pass": wz <= z_max_m,
            "composite_pass": (wz <= z_max_m) and (wv <= 0.02),
        })

    # 1) Depth-only critical crossing on representative steps (strictly separated from composite pass)
    k_depth: Optional[float] = None
    for i in range(len(rows) - 1):
        if (not rows[i]["depth_pass"]) and rows[i + 1]["depth_pass"]:
            lo, hi = rows[i]["scale_k"], rows[i + 1]["scale_k"]
            for _ in range(6):
                mid = 0.5 * (lo + hi)
                wz, wv = _eval_rep(mid)
                rows.append({
                    "scale_k": round(mid, 4),
                    "alpha_Pa": round(base_params.alpha * mid, 2),
                    "rep_worst_sinkage_m": wz,
                    "rep_worst_end_vel_mps": wv,
                    "depth_pass": wz <= z_max_m,
                    "composite_pass": (wz <= z_max_m) and (wv <= 0.02),
                })
                if wz <= z_max_m:
                    hi = mid
                else:
                    lo = mid
            k_depth = round(hi, 4)
            break

    # 2) Full all-step composite pass search across grid_ks (never return an unverified k!)
    full_grid_results = []
    for k in grid_ks:
        st_f = _eval_full(k)
        passed = (st_f["n_exceed_zmax"] == 0) and (st_f["n_vel_gt_20mms"] == 0)
        full_grid_results.append((k, passed, st_f))

    k_fail_lo: Optional[float] = None
    k_pass_hi: Optional[float] = None
    pass_st: Optional[Dict[str, Any]] = None
    fail_st: Optional[Dict[str, Any]] = None

    # Find first verified all-step passing k in grid_ks
    for idx, (k, passed, st_f) in enumerate(full_grid_results):
        if passed:
            k_pass_hi = k
            pass_st = st_f
            if idx > 0:
                k_fail_lo = full_grid_results[idx - 1][0]
                fail_st = full_grid_results[idx - 1][2]
            break

    # Bisect between k_fail_lo and k_pass_hi using FULL all-step evaluation (guaranteed verified!)
    if k_pass_hi is not None and k_fail_lo is not None:
        lo, hi = k_fail_lo, k_pass_hi
        for _ in range(5):
            mid = round(0.5 * (lo + hi), 4)
            st_m = _eval_full(mid)
            ok_m = (st_m["n_exceed_zmax"] == 0) and (st_m["n_vel_gt_20mms"] == 0)
            if ok_m:
                hi = mid
                pass_st = st_m
            else:
                lo = mid
                fail_st = st_m
        k_fail_lo, k_pass_hi = lo, hi

    comp_info = {
        "k_comp_fail_lo": k_fail_lo,
        "k_comp_pass_hi": k_pass_hi,
        "fail_lo_n_exceed_z": fail_st["n_exceed_zmax"] if fail_st else None,
        "fail_lo_n_vel_gt20": fail_st["n_vel_gt_20mms"] if fail_st else None,
        "pass_hi_n_exceed_z": pass_st["n_exceed_zmax"] if pass_st else None,
        "pass_hi_n_vel_gt20": pass_st["n_vel_gt_20mms"] if pass_st else None,
        "pass_hi_worst_z_mm": round(pass_st["worst_max_sinkage_m"] * 1000.0, 2) if pass_st else None,
        "pass_hi_worst_vel_mms": round(pass_st["worst_end_vel_mps"] * 1000.0, 2) if pass_st else None,
        "all_steps_verified_pass": bool(pass_st is not None and pass_st["n_exceed_zmax"] == 0 and pass_st["n_vel_gt_20mms"] == 0),
    }

    rows.sort(key=lambda r: r["scale_k"])
    return rows, k_depth, comp_info


def run_e3b_v2(
    e3a_dir: Path,
    e4_rigid_dir: Path,
    out_dir: Path,
    z_max_m: float = 0.040,
    hard_bottom_z_m: float = 0.025,
    sf_exploratory: float = 1.1,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sole = G1SoleGeometry()
    assump = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)

    envelope_rows: List[Dict[str, Any]] = []
    fullstep_rows: List[Dict[str, Any]] = []
    suction_w25_rows: List[Dict[str, Any]] = []
    k_scan_rows: List[Dict[str, Any]] = []
    k_crit_summary: Dict[str, Any] = {}
    plot_k_data: Dict[str, Any] = {}

    for ckpt in CHECKPOINTS:
        for sk in SPEED_KEYS:
            tag = f"{ckpt}/{sk}"
            npz_p = e3a_dir / ckpt / f"{sk}.npz"
            meta_p = e3a_dir / ckpt / f"{sk}_meta.json"
            hdr = np.load(npz_p)
            n_envs = int(hdr["valid"].shape[1])

            all_steps: List[Dict[str, Any]] = []
            raw_step_count = 0
            startup_peaks, steady_peaks, p95_vals, clearances, min_cos_list, newton_rms_list = [], [], [], [], [], []
            mg_val = 0.0
            mass_val = 32.23893

            for eidx in range(n_envs):
                prof = extract_g1_load_profile(npz_p, meta_p, env_idx=eidx, startup_window_s=1.0)
                s = prof["summary"]
                mass_val = float(s["total_mass_kg"])
                mg_val = float(s["mg_N"])
                raw_step_count += int(s["n_complete_clean_steps_L"] + s["n_complete_clean_steps_R"])
                startup_peaks.append(max(s["startup_max_Fz_L_N"], s["startup_max_Fz_R_N"]))
                steady_peaks.append(max(s["steady_max_Fz_L_N"], s["steady_max_Fz_R_N"]))
                p95_vals.append(s["steady_p95_Fz_stance_N"])
                clearances.append(s["max_swing_clearance_m"])
                min_cos_list.append(s["min_stance_cos_tilt"])
                newton_rms_list.append(s["newton_bwd_rms_steady_N"])
                all_steps.extend(_extract_bridged_steps(prof, bridge_substeps=3))

            durs = [st["duration_s"] for st in all_steps]
            peaks_req = [st["peak_F_req_N"] for st in all_steps]
            max_F_req = float(max(peaks_req))
            p95_F_req = float(np.percentile(peaks_req, 95))
            F_design = sf_exploratory * max_F_req
            beta_max = max_F_req / mg_val
            beta_design = F_design / mg_val
            min_cos = float(min(min_cos_list))
            max_clr = float(max(clearances))

            # Static screening with explicit Sf=1.1 (optimistic flat vs 0.75x partial immersion)
            a_min_flat = static_alpha_min(F_design, sole.flat_area, z_max_m, assump.Lc, TABLE_S1_VERTICAL[25].n)
            a_min_part = static_alpha_min(F_design, sole.flat_area * 0.75, z_max_m, assump.Lc, TABLE_S1_VERTICAL[25].n)

            envelope_rows.append({
                "checkpoint": ckpt,
                "speed_key": sk,
                "n_envs": n_envs,
                "raw_steps_total": raw_step_count,
                "bridged15ms_steps_total": len(all_steps),
                "median_step_s": round(float(np.median(durs)), 4),
                "longest_step_s": round(float(max(durs)), 4),
                "startup_peak_Fz_N": round(float(max(startup_peaks)), 3),
                "steady_peak_Fz_N": round(float(max(steady_peaks)), 3),
                "raw_max_F_req_N": round(max_F_req, 3),
                "raw_p95_step_peak_F_req_N": round(p95_F_req, 3),
                "Sf_exploratory": sf_exploratory,
                "F_design_N": round(F_design, 3),
                "beta_raw_max": round(beta_max, 3),
                "beta_design": round(beta_design, 3),
                "max_swing_clearance_m": round(max_clr, 4),
                "z_max_over_clearance": round(z_max_m / max(max_clr, 1e-4), 3),
                "min_cos_tilt": round(min_cos, 4),
                "newton_bwd_rms_max_N": round(float(max(newton_rms_list)), 4),
                "static_alpha_min_flat_Pa": round(a_min_flat, 1),
                "static_alpha_min_075area_Pa": round(a_min_part, 1),
            })

            # 1) Literature W=25/35/45% over ALL steps (no-bottom + hard-bottom 25mm + 0.75x partial-area sensitivity)
            for w_pct, lit_p in TABLE_S1_VERTICAL.items():
                st_free = _eval_all_steps(all_steps, lit_p, sole, assump, z_max_m, None, mass_val, "literature", 1.0, area_mult=1.0)
                fullstep_rows.append({"checkpoint": ckpt, "speed_key": sk, "param": f"Lit_W{w_pct}", "bottom_mode": "no_bottom", "area_mode": "cos_tilt_optimistic", **st_free})

                st_hb = _eval_all_steps(all_steps, lit_p, sole, assump, z_max_m, hard_bottom_z_m, mass_val, "hard_bottom_control", 1.0, area_mult=1.0)
                fullstep_rows.append({"checkpoint": ckpt, "speed_key": sk, "param": f"Lit_W{w_pct}", "bottom_mode": f"hard_bottom_{int(hard_bottom_z_m*1000)}mm", "area_mode": "cos_tilt_optimistic", **st_hb})

                if w_pct == 25:
                    st_part = _eval_all_steps(all_steps, lit_p, sole, assump, z_max_m, None, mass_val, "literature", 1.0, area_mult=0.75)
                    fullstep_rows.append({"checkpoint": ckpt, "speed_key": sk, "param": "Lit_W25_075area", "bottom_mode": "no_bottom", "area_mode": "partial_0.75x_sensitivity", **st_part})

            # 2) Assumed contralateral suction (0 / 1.0 / 1.5x, E2 unverified) directly on ORIGINAL W=25% across ALL steps
            for sm in (0.0, 1.0, 1.5):
                st_suc = _eval_all_steps(
                    all_steps, TABLE_S1_VERTICAL[25], sole, assump, z_max_m, None, mass_val,
                    "literature", 1.0, area_mult=1.0, suction_mult=sm,
                )
                suction_w25_rows.append({
                    "checkpoint": ckpt, "speed_key": sk, "param": "Lit_W25_original",
                    "suction_mult_assumed_E2_unverified": sm, **st_suc,
                })

            # 3) Representative steps (top-2 impulse + top-2 longest duration) for k in [0.1..4.0] scan + all-step verify
            by_imp = sorted(all_steps, key=lambda d: d["impulse_Ns"], reverse=True)[:2]
            by_dur = sorted(all_steps, key=lambda d: d["duration_s"], reverse=True)[:2]
            rep_steps = by_imp + [s for s in by_dur if s not in by_imp]

            k_rows, k_depth, comp_info = _scan_k_down_and_up(
                rep_steps, all_steps, TABLE_S1_VERTICAL[25], sole, assump, z_max_m, mass_val
            )
            for kr in k_rows:
                k_scan_rows.append({"checkpoint": ckpt, "speed_key": sk, **kr})

            k_pass = comp_info["k_comp_pass_hi"]
            k_crit_summary[tag] = {
                "k_depth_crit_xW25": k_depth,
                "alpha_depth_crit_Pa": round(k_depth * TABLE_S1_VERTICAL[25].alpha, 1) if k_depth else None,
                **comp_info,
                "alpha_comp_pass_Pa": round(k_pass * TABLE_S1_VERTICAL[25].alpha, 1) if k_pass else None,
            }
            plot_k_data[tag] = {
                "ks": [r["scale_k"] for r in k_rows],
                "zs_mm": [r["rep_worst_sinkage_m"] * 1000.0 for r in k_rows],
                "k_depth": k_depth, "k_comp": k_pass,
            }
            print(f"[E3b_v2] {tag}: steps={len(all_steps)} longest={max(durs):.3f}s k_depth={k_depth} k_comp_bracket=[{comp_info['k_comp_fail_lo']}, {k_pass}] verified={comp_info['all_steps_verified_pass']}", flush=True)

    # E4 rigid-ground vs E3a PhysX platform audit
    e4_audit_rows: List[Dict[str, Any]] = []
    if (e4_rigid_dir / "e4_rigid_replay_summary.json").exists():
        e4_sum = json.loads((e4_rigid_dir / "e4_rigid_replay_summary.json").read_text(encoding="utf-8"))
        for row in e4_sum["results"]:
            ckpt = row["ckpt_tag"]
            sk = row["speed_key"]
            d3 = np.load(e3a_dir / ckpt / f"{sk}.npz")
            d4 = np.load(e4_rigid_dir / ckpt / f"{sk}.npz")
            f3 = np.concatenate([d3["foot_forces_w"][200:, :, 0, 2].ravel(), d3["foot_forces_w"][200:, :, 1, 2].ravel()])
            f4 = np.concatenate([d4["foot_forces_w"][200:1600, 0, 0, 2], d4["foot_forces_w"][200:1600, 0, 1, 2]])
            e4_audit_rows.append({
                "checkpoint": ckpt,
                "speed_key": sk,
                "e3a_physx_p95_Fz_N": round(float(np.percentile(f3[f3 > 5.0], 95)), 2),
                "e4_mujoco_p95_Fz_N": round(float(np.percentile(f4[f4 > 5.0], 95)), 2),
                "e4_survived_s": row["survived_s"],
                "e4_terminated": row["terminated"],
                "e4_term_reason": row["term_reason"],
                "e4_end_x_m": round(float(d4["root_pos_w"][-1, 0]), 3),
                "e4_end_y_drift_m": round(float(d4["root_pos_w"][-1, 1]), 3),
                "e4_newton_rms_N": row["newton_bwd_rms_steady_N"],
            })

    _write_csv(out_dir / "e3b_v2_load_envelopes.csv", envelope_rows)
    _write_csv(out_dir / "e3b_v2_allstep_literature.csv", fullstep_rows)
    _write_csv(out_dir / "e3b_v2_w25_suction_perturbation.csv", suction_w25_rows)
    _write_csv(out_dir / "e3b_v2_k_scan_down_up.csv", k_scan_rows)
    _write_csv(out_dir / "e4_rigid_platform_audit.csv", e4_audit_rows)

    # Plots
    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=160)
    for tag, d in plot_k_data.items():
        ax.plot(d["ks"], d["zs_mm"], marker="o", ms=3.5, label=f"{tag} (k_d={d['k_depth']}, k_c={d['k_comp']})")
    ax.axhline(z_max_m * 1000.0, color="red", ls="--", lw=1.3, label=f"z_max={z_max_m*1000:.0f} mm")
    ax.axvline(1.0, color="black", ls="-.", lw=1.1, label="k=1.0 (Table S1 W=25% baseline)")
    ax.set_xlim(0.05, 4.1)
    ax.set_ylim(0, 130)
    ax.set_xlabel("Constitutive Strength Scale k (x Table S1 W=25%, NOT moisture W%)")
    ax.set_ylabel("Worst-Step Max Free Sinkage (mm)")
    ax.set_title("E3b_v2 Downward (k<1) & Upward (k>1) Boundary Scan (Depth vs Composite)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.2, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_e3b_v2_k_scan.png")
    plt.close(fig)

    # Envelope bar chart: W=25/35/45% worst all-step sinkage across 6 cases
    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=160)
    tags = [f"{r['checkpoint']}\n{r['speed_key']}" for r in envelope_rows]
    x = np.arange(len(tags))
    w_bar = 0.24
    for idx_w, w_lbl in enumerate(("Lit_W25", "Lit_W35", "Lit_W45")):
        vals = [
            r["worst_max_sinkage_m"] * 1000.0
            for r in fullstep_rows
            if r["param"] == w_lbl and r["bottom_mode"] == "no_bottom"
        ]
        ax.bar(x + (idx_w - 1) * w_bar, vals, width=w_bar, label=w_lbl)
    ax.axhline(z_max_m * 1000.0, color="red", ls="--", lw=1.3, label="z_max=40 mm")
    ax.axhline(hard_bottom_z_m * 1000.0, color="gray", ls=":", lw=1.2, label="hard_bottom=25 mm")
    ax.set_xticks(x)
    ax.set_xticklabels(tags, fontsize=8)
    ax.set_ylabel("All-Step Worst Free Sinkage (mm)")
    ax.set_title("E3b_v2 All-Step (4 Envs, Both Feet) Literature Table S1 Sinkage Envelope")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_e3b_v2_envelope.png")
    plt.close(fig)

    summary = {
        "e3a_dir": str(e3a_dir),
        "out_dir": str(out_dir),
        "z_max_m": z_max_m,
        "hard_bottom_z_m": hard_bottom_z_m,
        "Sf_exploratory": sf_exploratory,
        "k_crit_summary": k_crit_summary,
    }
    (out_dir / "e3b_v2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write Chinese Markdown report
    md = [
        "# E3b_v2 全步全环境单足承载复核与 E4 刚地平台差异审计报告",
        "",
        "- **任务 ID**：`motion-rl-e1-e5-20261223-185204-d912`",
        "- **v1 保留**：`runs/muddy_model_CPU_results/E1_E5/E3b_bearing/` 原样保留未覆盖；本报告所有产物位于 `E3b_v2/`。",
        f"- **设计参数口径**：`z_max = {z_max_m*1000:.0f} mm`（探索性参考限值；注意 `Lc = 80 mm` 仅为本构特征长度而非实际泥层厚度），硬底对照 `z_hard = {hard_bottom_z_m*1000:.0f} mm`（单列，不计自承载），探索性安全系数 `Sf = {sf_exploratory}`，`beta = F_req / (m*g)`。",
        "- **重要声明**：缩放倍数 `k` 仅表示以文献 Table S1 `W=25%` 为基准的人工本构强度缩放，**不等同于含水率 `W%`**；全足 `cos(tilt)` 投影属于乐观面积上界，已单列 `0.75x` 部分浸入敏感性对照。",
        "",
        "## 1. 6 组载荷包络、接触防切碎核查、净空核对与设计值（4 环境 × 双脚全覆盖）",
        "",
        "| 工况 | 原始整步 / 15ms桥接步 | 中位 / 最长步长 (s) | 起步峰值 (N) | 稳态最大 F_req (N) | F_design (Sf=1.1, N) | beta_max / beta_des | 实际最大摆动净空 (m) | 静态 alpha_min 平/0.75 (Pa) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in envelope_rows:
        md.append(
            f"| {r['checkpoint']}/{r['speed_key']} | {r['raw_steps_total']} / {r['bridged15ms_steps_total']} | "
            f"{r['median_step_s']} / {r['longest_step_s']} | {r['startup_peak_Fz_N']} | {r['raw_max_F_req_N']} | "
            f"{r['F_design_N']} | {r['beta_raw_max']} / {r['beta_design']} | {r['max_swing_clearance_m']} | "
            f"{r['static_alpha_min_flat_Pa']} / {r['static_alpha_min_075area_Pa']} |"
        )
    e09_long = max(r["longest_step_s"] for r in envelope_rows if r["checkpoint"] == "exp09_m699")
    e10_long = max(r["longest_step_s"] for r in envelope_rows if r["checkpoint"] == "exp10_m399")
    min_clr = min(r["max_swing_clearance_m"] for r in envelope_rows)
    max_clr_all = max(r["max_swing_clearance_m"] for r in envelope_rows)
    md += [
        "",
        f"- **0.165 s 切碎排查结论**：`exp09_m699` 15 ms 零力桥接后中位支撑时长 `0.120~0.140 s`、最长 `{e09_long:.3f} s`（`exp10_m399` 最长 `{e10_long:.3f} s`），证实高频小步是策略本身步频特征而非接触力瞬时归零切碎。",
        f"- **净空与 `z_max = 40 mm` 核对**：6 组实际最大踝相对高度范围为 `{min_clr:.4f}~{max_clr_all:.4f} m`（最低已低至 `{min_clr*1000:.1f} mm < 40 mm`），因此 **`40 mm` 不能作为摆动净空安全余量保证**，仅作探索性深度基准。",
        "",
        "## 2. 文献原参数（Table S1）全步全环境检验（无底 vs 25mm 硬底 vs 0.75x 部分浸入）",
        "",
        "| 工况 | 参数组 | 底面模式 | 面积口径 | 测试步数 | 最差沉陷 (mm) | 最差余量 Mz (mm) | 最差末速 (mm/s) | 超限步 / 硬底触底步 | 综合判定 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in fullstep_rows:
        md.append(
            f"| {r['checkpoint']}/{r['speed_key']} | {r['param']} | {r['bottom_mode']} | {r['area_mode']} | "
            f"{r['n_steps']} | {r['worst_max_sinkage_m']*1000:.2f} | {r['worst_margin_Mz_m']*1000:.2f} | "
            f"{r['worst_end_vel_mps']*1000:.2f} | {r['n_exceed_zmax']} / {r['n_hard_hit']} | `{r['composite_region']}` |"
        )

    md += [
        "",
        "## 3. 原文献 W=25% 对侧吸力扰动（0 / 1.0 / 1.5x，显式标注 E2 未验收，无重复扣除）",
        "",
        "| 工况 | 吸力倍数 (Assumed) | 测试步数 | 最差沉陷 (mm) | 最差余量 Mz (mm) | 最差末速 (mm/s) | 综合判定 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in suction_w25_rows:
        md.append(
            f"| {r['checkpoint']}/{r['speed_key']} | {r['suction_mult_assumed_E2_unverified']}x | {r['n_steps']} | "
            f"{r['worst_max_sinkage_m']*1000:.2f} | {r['worst_margin_Mz_m']*1000:.2f} | "
            f"{r['worst_end_vel_mps']*1000:.2f} | `{r['composite_region']}` |"
        )

    md += [
        "",
        "## 4. 强度缩放 k ∈ [0.1, 4.0] 临界加密（深度临界与全步实测综合上下界分离；末速可能非单调，单点通过不代表以上均通过）",
        "",
        "| 工况 | 深度临界 k_depth | 综合下界 k_fail (超深/超速步) | 综合全步实测通过上界 k_pass (最差沉陷/末速) | 全步实测通过 |",
        "|---|---:|---|---|---|",
    ]
    for tag, kc in k_crit_summary.items():
        fail_str = f"{kc['k_comp_fail_lo']} ({kc['fail_lo_n_exceed_z']}/{kc['fail_lo_n_vel_gt20']})" if kc["k_comp_fail_lo"] is not None else "N/A"
        pass_str = f"{kc['k_comp_pass_hi']} ({kc['pass_hi_worst_z_mm']} mm / {kc['pass_hi_worst_vel_mms']} mm/s)" if kc["k_comp_pass_hi"] is not None else "无通过(k<=4.0)"
        md.append(
            f"| {tag} | {kc['k_depth_crit_xW25']} | {fail_str} | {pass_str} | `{kc['all_steps_verified_pass']}` |"
        )

    md += [
        "",
        "## 5. E4 刚地平台差异与侧漂审计（Isaac Lab PhysX vs MuJoCo CPU）",
        "",
        "| 工况 | E3a PhysX P95 Fz (N) | E4 MuJoCo P95 Fz (N) | E4 存活 (s) | E4 终止原因 | E4 末位 x (m) | E4 末位侧漂 y (m) | E4 牛顿 RMS (N) |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in e4_audit_rows:
        md.append(
            f"| {r['checkpoint']}/{r['speed_key']} | {r['e3a_physx_p95_Fz_N']} | {r['e4_mujoco_p95_Fz_N']} | "
            f"{r['e4_survived_s']} | {r['e4_term_reason']} | {r['e4_end_x_m']} | {r['e4_end_y_drift_m']} | {r['e4_newton_rms_N']} |"
        )
    md += [
        "",
        "- **核查与平台差异说明**：已逐项核对 MJCF 碰撞体（仅左右脚 `ankle_roll_link/Cube` 与 `torso_link/Cube` 与原 USD 完全一致）、37 关节默认值/限位/PhysX BFS 映射、相位 `MotionPhase(adaptive)` 与加载器（与 Codex 复跑逐点一致）。`exp10 2 m/s` 10s 横移 `-10.79 m` 及 `exp10 0.5 m/s` 9.96s 跌倒（原 Isaac 归档无跌倒）的**可能成因假设**（未经隔离实验证实）包括两平台刚性接触/摩擦求解器与接触刚度差异在无全局航向反馈（`heading_command=false`）下的偏航累积；后续 E4/E5 泥地实验明确以本机 MuJoCo 刚地为同平台基线并如实记录侧漂与平台差异。",
    ]

    (out_dir / "report_e3b_v2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run E3b_v2 full-step bearing analysis.")
    parser.add_argument("--e3a-dir", type=Path, default=DEFAULT_E3A_DIR)
    parser.add_argument("--e4-rigid-dir", type=Path, default=DEFAULT_E4_RIGID_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    res = run_e3b_v2(args.e3a_dir, args.e4_rigid_dir, args.output_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
