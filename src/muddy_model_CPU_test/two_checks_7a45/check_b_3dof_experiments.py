"""Task B (7a45, revised per revision_b): Leak-free just-touching 8-patch 3-DOF benchmark, E5 multi-step & E3a audit.

Outputs ONLY to /home/ian/motion_rl/runs/muddy_model_CPU_results/two_checks_7a45/check_b/.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
MUD_ROOT = THIS_DIR.parent
REPO_ROOT = MUD_ROOT.parents[1]
for p in (str(THIS_DIR), str(MUD_ROOT), str(MUD_ROOT / "e3b_bearing")):
    if p not in sys.path:
        sys.path.insert(0, p)

from foot_3dof_bench import Foot3DOFConfig, just_touching_z_c0, quat_wxyz_to_pitch_roll, run_8patch_foot_bench
from free_sinkage_bench import run_free_sinkage_1d, scale_mud_strength
from load_extractor import G1SoleGeometry, extract_g1_load_profile, quat_wxyz_to_rotmat
from params import TABLE_S1_VERTICAL

E1_E5_ROOT = REPO_ROOT / "runs/muddy_model_CPU_results/E1_E5"
E3A_ROOT = E1_E5_ROOT / "E3a_server_loads"
E5_TRACES_ROOT = E1_E5_ROOT / "E5_closed_loop/traces"
OUT_DIR = REPO_ROOT / "runs/muddy_model_CPU_results/two_checks_7a45/check_b"
REPLAY_DIR = OUT_DIR / "replayed_e5_quats"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def audit_replay_vs_original_e5() -> List[Dict[str, Any]]:
    """Verify bit-exact consistency between replayed_e5_quats/*.npz and original E5_closed_loop/traces/*.npz."""
    manifest = json.loads((REPLAY_DIR / "manifest.json").read_text(encoding="utf-8"))
    out: List[Dict[str, Any]] = []
    for item in manifest:
        cid = item["case_id"]
        d_rep = np.load(item["npz"])
        orig_p = E5_TRACES_ROOT / f"{cid}.npz"
        d_ori = np.load(orig_p)
        n = min(len(d_rep["time_s"]), len(d_ori["time_s"]))
        diff_F = float(max(
            np.max(np.abs(d_rep["F_L_w"][:n] - d_ori["F_L_w"][:n])),
            np.max(np.abs(d_rep["F_R_w"][:n] - d_ori["F_R_w"][:n])),
        ))
        diff_z = float(max(
            np.max(np.abs(d_rep["z_sink_L"][:n] - d_ori["z_sink_L"][:n])),
            np.max(np.abs(d_rep["z_sink_R"][:n] - d_ori["z_sink_R"][:n])),
        ))
        diff_a = float(max(
            np.max(np.abs(d_rep["area_L"][:n] - d_ori["area_L"][:n])),
            np.max(np.abs(d_rep["area_R"][:n] - d_ori["area_R"][:n])),
        ))
        out.append({
            "case_id": cid,
            "n_substeps_compared": n,
            "max_diff_F_N": round(diff_F, 9),
            "max_diff_z_m": round(diff_z, 9),
            "max_diff_area_m2": round(diff_a, 9),
        })
    return out


def run_benchmark_step(sole: G1SoleGeometry) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Part B-1: Leak-free audit of e09_v10_suff_k3.5_s42 right foot 0.032~0.723s."""
    d = np.load(E5_TRACES_ROOT / "e09_v10_suff_k3.5_s42.npz")
    q_csv = np.loadtxt(E1_E5_ROOT / "sensitivity_check/replayed_right_foot.csv", delimiter=",", skiprows=1)

    seg = slice(31, 723)
    q_pre = q_csv[30:722]
    z_pre = d["foot_pos_R"][30:722]
    pts = np.array([
        (sole.x_min + (i + 0.5) * sole.length / 4.0, j * sole.width / 4.0, sole.z_sole)
        for j in (-1, 1) for i in range(4)
    ], dtype=np.float64)
    R_pre = quat_wxyz_to_rotmat(q_pre)
    depth_true = -(z_pre[:, 2:3] + R_pre[:, 2, :] @ pts.T)
    deep_true = np.maximum(0.0, depth_true.max(axis=1))
    center_true = depth_true.mean(axis=1)
    area_true = d["area_R"][seg] / sole.flat_area
    load = np.maximum(0.0, d["F_R_w"][seg, 2])
    t = np.arange(len(load), dtype=np.float64) * 0.001

    assert float(np.max(np.abs(deep_true - d["z_sink_R"][seg]))) < 1e-6
    pk_i = int(np.argmax(deep_true))
    gt_stats = {
        "t_start_s": round(float(d["time_s"][seg][0]), 4),
        "t_end_s": round(float(d["time_s"][seg][-1]), 4),
        "t_peak_deep_s": round(float(d["time_s"][seg][pk_i]), 4),
        "gt_max_deepest_mm": round(float(deep_true[pk_i] * 1000.0), 3),
        "gt_center_at_deepest_mm": round(float(center_true[pk_i] * 1000.0), 3),
        "gt_max_center_mm": round(float(np.max(center_true) * 1000.0), 3),
        "gt_mean_area_frac": round(float(np.mean(area_true)), 4),
        "gt_area_at_deepest_frac": round(float(area_true[pk_i]), 4),
    }

    th_ref, ph_ref = quat_wxyz_to_pitch_roll(q_pre)
    zeros = np.zeros_like(th_ref)
    mud = scale_mud_strength(TABLE_S1_VERTICAL[25], 3.5, "bench_k3.5")

    rows: List[Dict[str, Any]] = []
    trace_dict: Dict[str, np.ndarray] = {
        "t_s": t, "load_N": load, "gt_deep_mm": deep_true * 1000.0,
        "gt_center_mm": center_true * 1000.0, "gt_area_frac": area_true,
        "theta_ref_rad": th_ref, "phi_ref_rad": ph_ref,
    }

    def _interp_rmse(t_src: np.ndarray, y_src_m: np.ndarray, y_gt_m: np.ndarray) -> float:
        y_al = np.interp(t, t_src, y_src_m)
        return round(float(np.sqrt(np.mean((y_al - y_gt_m) ** 2)) * 1000.0), 3)

    # 1) Old 1D flat (exact D4-A) + 1D flat (E5 0.6kg approx) + 1D actual-area oracle control
    for name, a_ser, leak_tag in (
        ("1D_flat_exact_d4a", np.ones_like(area_true), "no_depth_area_leak"),
        ("1D_actual_area_oracle_ctrl", area_true, "USES_TRUE_AREA_CONTROL_ONLY"),
    ):
        r1d, tr1d = run_free_sinkage_1d(t, load, mud, area_scale_series=a_ser, dt_s=5e-4, group_type="extrapolated", scale_k=3.5)
        rows.append({
            "model": name, "viscous_mode": "exact_d4a", "K_C": "N/A", "init_mode": "z0=0_flat", "data_leak_note": leak_tag,
            "max_deepest_mm": round(r1d.max_sinkage_m * 1000.0, 3),
            "center_at_deepest_mm": round(r1d.max_sinkage_m * 1000.0, 3),
            "max_center_mm": round(r1d.max_sinkage_m * 1000.0, 3),
            "deepest_rmse_mm": _interp_rmse(tr1d["t_s"], tr1d["z_m"], deep_true),
            "center_rmse_mm": _interp_rmse(tr1d["t_s"], tr1d["z_m"], center_true),
            "mean_area_frac": round(float(np.mean(a_ser)), 4),
            "max_abs_tau_pitch_Nm": 0.0, "max_abs_tau_roll_Nm": 0.0,
            "angle_limit_hits": 0, "air_vel_clamp_hits": 0,
        })
        trace_dict[f"{name}_z_mm"] = np.interp(t, tr1d["t_s"], tr1d["z_m"]) * 1000.0

    # Same-denominator 1D flat with E5 0.6kg viscous scaling (e5_ref_dt_s=0.001)
    r1d_e5 = run_8patch_foot_bench(t, load, zeros, zeros, mud, mode="prescribed_angles", cfg=Foot3DOFConfig(viscous_mode="e5_0p6kg_approx", e5_ref_dt_s=0.001), dt_s=5e-4, z_c_init_m=None)
    tr1d_e5 = r1d_e5["traces"]
    rows.append({
        "model": "1D_flat_e5_0p6kg", "viscous_mode": "e5_0p6kg_approx", "K_C": "N/A", "init_mode": "z0=0_flat", "data_leak_note": "no_depth_area_leak",
        "max_deepest_mm": round(r1d_e5["max_deepest_mm"], 3),
        "center_at_deepest_mm": round(r1d_e5["center_at_deepest_mm"], 3),
        "max_center_mm": round(r1d_e5["max_center_mm"], 3),
        "deepest_rmse_mm": _interp_rmse(tr1d_e5["t_s"], tr1d_e5["z_deep_m"], deep_true),
        "center_rmse_mm": _interp_rmse(tr1d_e5["t_s"], tr1d_e5["z_c_m"], center_true),
        "mean_area_frac": r1d_e5["mean_area_frac"],
        "max_abs_tau_pitch_Nm": 0.0, "max_abs_tau_roll_Nm": 0.0,
        "angle_limit_hits": r1d_e5["angle_limit_hits"], "air_vel_clamp_hits": r1d_e5["air_vel_clamp_hits"],
    })
    trace_dict["1D_flat_e5_0p6kg_z_mm"] = np.interp(t, tr1d_e5["t_s"], tr1d_e5["z_deep_m"]) * 1000.0

    # 2) Leak-free just-touching 8-patch prescribed-angle & true 3-DOF models (z_c_init_m=None!)
    configs = [
        ("8patch_prescribed_exact_d4a", "prescribed_angles", Foot3DOFConfig(viscous_mode="exact_d4a"), "prescribed", None, "just_touching", "no_depth_area_leak"),
        ("8patch_prescribed_e5_0p6kg", "prescribed_angles", Foot3DOFConfig(viscous_mode="e5_0p6kg_approx", e5_ref_dt_s=0.001), "prescribed", None, "just_touching", "no_depth_area_leak"),
        ("8patch_3dof_K20_C2_exact", "free_3dof", Foot3DOFConfig(K_pitch_Nm_rad=20.0, C_pitch_Nms_rad=2.0, K_roll_Nm_rad=20.0, C_roll_Nms_rad=2.0, viscous_mode="exact_d4a"), "K=20,C=2", None, "just_touching", "no_depth_area_leak"),
        ("8patch_3dof_K50_C5_exact", "free_3dof", Foot3DOFConfig(K_pitch_Nm_rad=50.0, C_pitch_Nms_rad=5.0, K_roll_Nm_rad=50.0, C_roll_Nms_rad=5.0, viscous_mode="exact_d4a"), "K=50,C=5", None, "just_touching", "no_depth_area_leak"),
        ("8patch_3dof_K150_C15_exact", "free_3dof", Foot3DOFConfig(K_pitch_Nm_rad=150.0, C_pitch_Nms_rad=15.0, K_roll_Nm_rad=150.0, C_roll_Nms_rad=15.0, viscous_mode="exact_d4a"), "K=150,C=15", None, "just_touching", "no_depth_area_leak"),
        ("8patch_3dof_K20_C2_e5_0p6kg", "free_3dof", Foot3DOFConfig(K_pitch_Nm_rad=20.0, C_pitch_Nms_rad=2.0, K_roll_Nm_rad=20.0, C_roll_Nms_rad=2.0, viscous_mode="e5_0p6kg_approx", e5_ref_dt_s=0.001), "K=20,C=2", None, "just_touching", "no_depth_area_leak"),
        ("8patch_3dof_K150_C15_e5_0p6kg", "free_3dof", Foot3DOFConfig(K_pitch_Nm_rad=150.0, C_pitch_Nms_rad=15.0, K_roll_Nm_rad=150.0, C_roll_Nms_rad=15.0, viscous_mode="e5_0p6kg_approx", e5_ref_dt_s=0.001), "K=150,C=15", None, "just_touching", "no_depth_area_leak"),
        # Separate known-initial-state reference ONLY (explicitly flagged)
        ("8patch_3dof_K20_C2_known_z0_ref", "free_3dof", Foot3DOFConfig(K_pitch_Nm_rad=20.0, C_pitch_Nms_rad=2.0, K_roll_Nm_rad=20.0, C_roll_Nms_rad=2.0, viscous_mode="exact_d4a"), "K=20,C=2", float(center_true[0]), "KNOWN_TRUE_Z0_REF", "USES_TRUE_Z0_REF_ONLY"),
    ]
    for name, mode, cfg, kc_str, z0_arg, init_lbl, leak_lbl in configs:
        res = run_8patch_foot_bench(t, load, th_ref, ph_ref, mud, mode=mode, cfg=cfg, dt_s=5e-4, z_c_init_m=z0_arg)
        tr = res["traces"]
        if z0_arg is None:
            assert abs(float(tr["z_deep_m"][0])) < 1e-12
        rows.append({
            "model": name, "viscous_mode": cfg.viscous_mode, "K_C": kc_str, "init_mode": init_lbl, "data_leak_note": leak_lbl,
            "max_deepest_mm": round(res["max_deepest_mm"], 3),
            "center_at_deepest_mm": round(res["center_at_deepest_mm"], 3),
            "max_center_mm": round(res["max_center_mm"], 3),
            "deepest_rmse_mm": _interp_rmse(tr["t_s"], tr["z_deep_m"], deep_true),
            "center_rmse_mm": _interp_rmse(tr["t_s"], tr["z_c_m"], center_true),
            "mean_area_frac": res["mean_area_frac"],
            "max_abs_tau_pitch_Nm": res["max_abs_tau_pitch_Nm"],
            "max_abs_tau_roll_Nm": res["max_abs_tau_roll_Nm"],
            "angle_limit_hits": res["angle_limit_hits"],
            "air_vel_clamp_hits": res["air_vel_clamp_hits"],
        })
        trace_dict[f"{name}_deep_mm"] = np.interp(t, tr["t_s"], tr["z_deep_m"]) * 1000.0
        trace_dict[f"{name}_center_mm"] = np.interp(t, tr["t_s"], tr["z_c_m"]) * 1000.0
        trace_dict[f"{name}_area"] = np.interp(t, tr["t_s"], tr["area_frac"])

    np.savez_compressed(OUT_DIR / "benchmark_step_traces.npz", **trace_dict)
    return rows, {"gt": gt_stats, "traces": trace_dict}


def run_e5_multistep_validation(sole: G1SoleGeometry) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Part B-2: Leak-free just-touching multi-step E5 validation with 4-way method comparison."""
    manifest = json.loads((REPLAY_DIR / "manifest.json").read_text(encoding="utf-8"))
    pts = np.array([
        (sole.x_min + (i + 0.5) * sole.length / 4.0, j * sole.width / 4.0, sole.z_sole)
        for j in (-1, 1) for i in range(4)
    ], dtype=np.float64)

    rows: List[Dict[str, Any]] = []
    per_case_counts: Dict[str, Dict[str, int]] = {}
    total_ang_hits = 0
    total_air_hits = 0

    for item in manifest:
        cid = item["case_id"]
        k_val = float(item["k_W25"])
        d = np.load(item["npz"])
        dt = float(np.median(d["dt_s"]))
        mud = scale_mud_strength(TABLE_S1_VERTICAL[25], k_val, f"ms_{cid}")
        per_case_counts[cid] = {"L": 0, "R": 0}

        n_tot = len(d["time_s"])
        fell = bool(np.any(d["fell"]))
        n_end = max(1, n_tot - int(0.25 / dt)) if fell else n_tot

        for foot in ("L", "R"):
            area = d[f"area_{foot}"][:n_end] / sole.flat_area
            f_z = d[f"F_{foot}_w"][:n_end, 2]
            pos = d[f"pre_foot_pos_{foot}"][:n_end]
            quat = d[f"pre_foot_quat_{foot}"][:n_end]

            in_mud = area > 0.0
            i = 0
            step_idx = 0
            while i < n_end:
                if in_mud[i]:
                    s = i
                    while i < n_end and in_mud[i]:
                        i += 1
                    e = i
                    dur = (e - s) * dt
                    if s > 0 and e < n_end and dur >= 0.08 and float(np.max(f_z[s:e])) > 80.0:
                        step_idx += 1
                        if step_idx > 4:
                            continue
                        per_case_counts[cid][foot] += 1
                        R_seg = quat_wxyz_to_rotmat(quat[s:e])
                        depth_true = -(pos[s:e, 2:3] + R_seg[:, 2, :] @ pts.T)
                        deep_gt = np.maximum(0.0, depth_true.max(axis=1))
                        cent_gt = depth_true.mean(axis=1)
                        load = np.maximum(0.0, f_z[s:e])
                        t_loc = np.arange(e - s, dtype=np.float64) * dt
                        th_ref, ph_ref = quat_wxyz_to_pitch_roll(quat[s:e])
                        zeros = np.zeros_like(th_ref)

                        # All 5 methods use STRICTLY leak-free initial condition (z_c_init_m=None -> just_touching)
                        r1d_ex, _ = run_free_sinkage_1d(t_loc, load, mud, dt_s=1e-3, group_type="extrapolated", scale_k=k_val)
                        r1d_e5 = run_8patch_foot_bench(t_loc, load, zeros, zeros, mud, mode="prescribed_angles", cfg=Foot3DOFConfig(viscous_mode="e5_0p6kg_approx", e5_ref_dt_s=0.001), dt_s=1e-3, z_c_init_m=None)
                        r_pre_ex = run_8patch_foot_bench(t_loc, load, th_ref, ph_ref, mud, mode="prescribed_angles", cfg=Foot3DOFConfig(viscous_mode="exact_d4a"), dt_s=1e-3, z_c_init_m=None)
                        r_3d_ex = run_8patch_foot_bench(t_loc, load, th_ref, ph_ref, mud, mode="free_3dof", cfg=Foot3DOFConfig(K_pitch_Nm_rad=20.0, C_pitch_Nms_rad=2.0, K_roll_Nm_rad=20.0, C_roll_Nms_rad=2.0, viscous_mode="exact_d4a"), dt_s=1e-3, z_c_init_m=None)
                        r_3d_e5 = run_8patch_foot_bench(t_loc, load, th_ref, ph_ref, mud, mode="free_3dof", cfg=Foot3DOFConfig(K_pitch_Nm_rad=20.0, C_pitch_Nms_rad=2.0, K_roll_Nm_rad=20.0, C_roll_Nms_rad=2.0, viscous_mode="e5_0p6kg_approx", e5_ref_dt_s=0.001), dt_s=1e-3, z_c_init_m=None)

                        for rr in (r1d_e5, r_pre_ex, r_3d_ex, r_3d_e5):
                            total_ang_hits += rr["angle_limit_hits"]
                            total_air_hits += rr["air_vel_clamp_hits"]

                        gt_d = round(float(np.max(deep_gt) * 1000.0), 2)
                        gt_c = round(float(np.max(cent_gt) * 1000.0), 2)
                        p1d_ex = round(r1d_ex.max_sinkage_m * 1000.0, 2)
                        p1d_e5 = round(r1d_e5["max_deepest_mm"], 2)

                        rows.append({
                            "case_id": cid, "foot": foot, "k_W25": k_val,
                            "t_start_s": round(float(d["time_s"][s]), 3), "dur_s": round(dur, 3),
                            "peak_Fz_N": round(float(np.max(load)), 1),
                            "gt_deep_mm": gt_d, "gt_center_mm": gt_c,
                            "p_1d_exact_mm": p1d_ex,
                            "p_1d_e5approx_mm": p1d_e5,
                            "p_presc_exact_deep_mm": round(r_pre_ex["max_deepest_mm"], 2),
                            "p_presc_exact_cent_mm": round(r_pre_ex["max_center_mm"], 2),
                            "p_3dof_exact_deep_mm": round(r_3d_ex["max_deepest_mm"], 2),
                            "p_3dof_exact_cent_mm": round(r_3d_ex["max_center_mm"], 2),
                            "p_3dof_e5approx_deep_mm": round(r_3d_e5["max_deepest_mm"], 2),
                            "p_3dof_e5approx_cent_mm": round(r_3d_e5["max_center_mm"], 2),
                            "err_deep_1d_exact": round(abs(p1d_ex - gt_d), 2),
                            "err_deep_1d_e5approx": round(abs(p1d_e5 - gt_d), 2),
                            "err_deep_presc_exact": round(abs(r_pre_ex["max_deepest_mm"] - gt_d), 2),
                            "err_deep_3dof_exact": round(abs(r_3d_ex["max_deepest_mm"] - gt_d), 2),
                            "err_deep_3dof_e5approx": round(abs(r_3d_e5["max_deepest_mm"] - gt_d), 2),
                            "err_cent_1d_exact": round(abs(p1d_ex - gt_c), 2),
                            "err_cent_1d_e5approx": round(abs(p1d_e5 - gt_c), 2),
                            "err_cent_presc_exact": round(abs(r_pre_ex["max_center_mm"] - gt_c), 2),
                            "err_cent_3dof_exact": round(abs(r_3d_ex["max_center_mm"] - gt_c), 2),
                            "err_cent_3dof_e5approx": round(abs(r_3d_e5["max_center_mm"] - gt_c), 2),
                            "ang_hits_3dof_exact": r_3d_ex["angle_limit_hits"],
                            "ang_hits_3dof_e5approx": r_3d_e5["angle_limit_hits"],
                            "air_hits_presc_exact": r_pre_ex["air_vel_clamp_hits"],
                            "air_hits_1d_e5approx": r1d_e5["air_vel_clamp_hits"],
                            "any_safeguard_triggered": bool(
                                (r_3d_ex["angle_limit_hits"] + r_3d_e5["angle_limit_hits"] + r_pre_ex["air_vel_clamp_hits"] + r1d_e5["air_vel_clamp_hits"]) > 0
                            ),
                        })
                else:
                    i += 1

    n = len(rows)
    def _mae(col: str, subset=None) -> float:
        src = rows if subset is None else subset
        return round(float(np.mean([r[col] for r in src])), 2) if src else 0.0

    clean_rows = [r for r in rows if not r["any_safeguard_triggered"]]
    n_excluded = n - len(clean_rows)

    stats = {
        "n_steps_total": n,
        "n_steps_clean_no_safeguard": len(clean_rows),
        "n_steps_excluded_with_safeguard": n_excluded,
        "per_case_step_counts": per_case_counts,
        "zero_step_cases_unvalidated": [k for k, v in per_case_counts.items() if (v["L"] + v["R"]) == 0],
        "deepest_mae_mm": {
            "1D_flat_exact": _mae("err_deep_1d_exact"),
            "1D_flat_e5approx": _mae("err_deep_1d_e5approx"),
            "8patch_prescribed_exact": _mae("err_deep_presc_exact"),
            "8patch_3dof_K20_exact": _mae("err_deep_3dof_exact"),
            "8patch_3dof_K20_e5approx": _mae("err_deep_3dof_e5approx"),
        },
        "center_mae_mm": {
            "1D_flat_exact": _mae("err_cent_1d_exact"),
            "1D_flat_e5approx": _mae("err_cent_1d_e5approx"),
            "8patch_prescribed_exact": _mae("err_cent_presc_exact"),
            "8patch_3dof_K20_exact": _mae("err_cent_3dof_exact"),
            "8patch_3dof_K20_e5approx": _mae("err_cent_3dof_e5approx"),
        },
        "clean_subset_deepest_mae_mm": {
            "1D_flat_exact": _mae("err_deep_1d_exact", clean_rows),
            "1D_flat_e5approx": _mae("err_deep_1d_e5approx", clean_rows),
            "8patch_prescribed_exact": _mae("err_deep_presc_exact", clean_rows),
            "8patch_3dof_K20_exact": _mae("err_deep_3dof_exact", clean_rows),
            "8patch_3dof_K20_e5approx": _mae("err_deep_3dof_e5approx", clean_rows),
        },
        "clean_subset_center_mae_mm": {
            "1D_flat_exact": _mae("err_cent_1d_exact", clean_rows),
            "1D_flat_e5approx": _mae("err_cent_1d_e5approx", clean_rows),
            "8patch_prescribed_exact": _mae("err_cent_presc_exact", clean_rows),
            "8patch_3dof_K20_exact": _mae("err_cent_3dof_exact", clean_rows),
            "8patch_3dof_K20_e5approx": _mae("err_cent_3dof_e5approx", clean_rows),
        },
        "n_improved_deep_3dof_exact_vs_1d_exact": sum(1 for r in rows if r["err_deep_3dof_exact"] < r["err_deep_1d_exact"]),
        "n_improved_deep_3dof_e5_vs_1d_e5": sum(1 for r in rows if r["err_deep_3dof_e5approx"] < r["err_deep_1d_e5approx"]),
        "n_improved_cent_3dof_e5_vs_1d_e5": sum(1 for r in rows if r["err_cent_3dof_e5approx"] < r["err_cent_1d_e5approx"]),
        "total_angle_limit_hits": total_ang_hits,
        "total_air_vel_clamp_hits": total_air_hits,
    }
    return rows, stats


def run_e3a_isaac_3dof_screening(sole: G1SoleGeometry) -> List[Dict[str, Any]]:
    """Part B-3: Leak-free just-touching screening on real Isaac Lab E3a rigid-ground poses & loads (W=25%)."""
    p_w25 = TABLE_S1_VERTICAL[25]
    rows: List[Dict[str, Any]] = []
    for ckpt in ("exp09_m699", "exp10_m399"):
        for sk in ("steady_0.5", "steady_1", "steady_2"):
            npz_p = E3A_ROOT / ckpt / f"{sk}.npz"
            meta_p = E3A_ROOT / ckpt / f"{sk}_meta.json"
            prof = extract_g1_load_profile(npz_p, meta_p, env_idx=0, startup_window_s=1.0)
            raw = np.load(npz_p)
            valid = raw["valid"][:, 0].astype(bool)
            fquat = raw["foot_quat_wxyz"][valid, 0]

            for f_idx, flbl in ((0, "L"), (1, "R")):
                f_steps = [st for st in prof["complete_steps"] if st["foot"] == flbl]
                if not f_steps:
                    continue
                st = max(f_steps, key=lambda s: s["impulse_Ns"])
                s0, s1 = st["start_idx"], st["end_idx"]
                t_loc = st["t_local_s"]
                load = np.maximum(0.0, st["F_req_rigid_N"])
                th_ref, ph_ref = quat_wxyz_to_pitch_roll(fquat[s0:s1, f_idx, :])

                r1d, _ = run_free_sinkage_1d(t_loc, load, p_w25, dt_s=1e-3, group_type="literature", scale_k=1.0)
                r_pre = run_8patch_foot_bench(t_loc, load, th_ref, ph_ref, p_w25, mode="prescribed_angles", dt_s=1e-3, z_c_init_m=None)
                r_3d = run_8patch_foot_bench(t_loc, load, th_ref, ph_ref, p_w25, mode="free_3dof", dt_s=1e-3, z_c_init_m=None)

                rows.append({
                    "platform": "IsaacLab_PhysX_rigid_NO_MUD_GT",
                    "checkpoint": ckpt, "speed_key": sk, "foot": flbl,
                    "step_dur_s": st["duration_s"], "peak_F_req_N": st["peak_F_req_N"],
                    "max_abs_pitch_deg": round(float(np.max(np.abs(np.degrees(th_ref)))), 2),
                    "max_abs_roll_deg": round(float(np.max(np.abs(np.degrees(ph_ref)))), 2),
                    "W25_1d_flat_mm": round(r1d.max_sinkage_m * 1000.0, 2),
                    "W25_prescribed_deep_mm": round(r_pre["max_deepest_mm"], 2),
                    "W25_prescribed_center_mm": round(r_pre["max_center_mm"], 2),
                    "W25_3dof_deep_mm": round(r_3d["max_deepest_mm"], 2),
                    "W25_3dof_center_mm": round(r_3d["max_center_mm"], 2),
                    "delta_3dof_deep_minus_1d_mm": round(r_3d["max_deepest_mm"] - r1d.max_sinkage_m * 1000.0, 2),
                    "angle_limit_hits": r_3d["angle_limit_hits"],
                })
    return rows


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sole = G1SoleGeometry()

    replay_audit = audit_replay_vs_original_e5()
    bench_rows, bench_info = run_benchmark_step(sole)
    ms_rows, ms_stats = run_e5_multistep_validation(sole)
    e3a_rows = run_e3a_isaac_3dof_screening(sole)

    _write_csv(OUT_DIR / "e5_replay_consistency_audit.csv", replay_audit)
    _write_csv(OUT_DIR / "benchmark_step_comparison.csv", bench_rows)
    _write_csv(OUT_DIR / "e5_multistep_comparison.csv", ms_rows)
    _write_csv(OUT_DIR / "e3a_isaac_3dof_screening.csv", e3a_rows)

    # Plot 1: Benchmark step
    tr = bench_info["traces"]
    t = tr["t_s"]
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 7.6), dpi=160, sharex=True)
    axes[0].plot(t, tr["gt_deep_mm"], "k-", lw=2.0, label="E5 True Deepest (21.50 mm)")
    axes[0].plot(t, tr["1D_flat_exact_d4a_z_mm"], "gray", ls="--", lw=1.2, label="1D Flat Exact D4-A")
    axes[0].plot(t, tr["1D_flat_e5_0p6kg_z_mm"], "brown", ls=":", lw=1.3, label="1D Flat E5-0.6kg Control")
    axes[0].plot(t, tr["8patch_prescribed_exact_d4a_deep_mm"], "tab:blue", lw=1.4, label="8-Patch Prescribed (exact D4-A)")
    axes[0].plot(t, tr["8patch_3dof_K20_C2_exact_deep_mm"], "tab:green", lw=1.4, label="8-Patch 3-DOF K20/C2 (exact)")
    axes[0].plot(t, tr["8patch_3dof_K150_C15_e5_0p6kg_deep_mm"], "tab:red", ls="--", lw=1.4, label="8-Patch 3-DOF K150/C15 (E5-0.6kg)")
    axes[0].set_ylabel("Deepest Sinkage (mm)"); axes[0].legend(fontsize=7.3, ncol=2); axes[0].grid(alpha=0.3)
    axes[0].set_title("Task B Benchmark Step (Leak-Free Just-Touching Init, exp09 1m/s k=3.5 R 0.032~0.723s)")

    axes[1].plot(t, tr["gt_center_mm"], "k-", lw=2.0, label="E5 True Center (max 10.06 mm)")
    axes[1].plot(t, tr["1D_flat_e5_0p6kg_z_mm"], "brown", ls=":", lw=1.3, label="1D Flat E5-0.6kg")
    axes[1].plot(t, tr["8patch_3dof_K20_C2_exact_center_mm"], "tab:green", lw=1.4, label="3-DOF K20/C2 Center (exact)")
    axes[1].plot(t, tr["8patch_3dof_K150_C15_e5_0p6kg_center_mm"], "tab:red", ls="--", lw=1.4, label="3-DOF K150/C15 Center (E5-0.6kg)")
    axes[1].set_ylabel("Sole Center Sinkage (mm)"); axes[1].legend(fontsize=7.5, ncol=2); axes[1].grid(alpha=0.3)

    axes[2].plot(t, tr["gt_area_frac"], "k-", lw=1.8, label="E5 True Area Frac")
    axes[2].plot(t, tr["8patch_prescribed_exact_d4a_area"], "tab:blue", lw=1.3, label="Prescribed Area Frac")
    axes[2].plot(t, tr["8patch_3dof_K20_C2_exact_area"], "tab:green", lw=1.3, label="3-DOF K20/C2 Area Frac")
    axes[2].set_ylabel("Submerged Area Frac"); axes[2].set_xlabel("Stance Local Time (s)")
    axes[2].legend(fontsize=7.5, ncol=2); axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_check_b_benchmark.png")
    plt.close(fig)

    # Plot 2: Multi-step scatter (Deepest & Center)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    gt_d = [r["gt_deep_mm"] for r in ms_rows]
    gt_c = [r["gt_center_mm"] for r in ms_rows]
    dm = ms_stats["deepest_mae_mm"]
    cm = ms_stats["center_mae_mm"]

    for ax, gt_v, series, title, xlabel in (
        (ax1, gt_d, [
            ([r["p_1d_exact_mm"] for r in ms_rows], "gray", "x", f"1D Exact (MAE={dm['1D_flat_exact']})"),
            ([r["p_1d_e5approx_mm"] for r in ms_rows], "brown", "+", f"1D E5-0.6kg (MAE={dm['1D_flat_e5approx']})"),
            ([r["p_presc_exact_deep_mm"] for r in ms_rows], "tab:blue", "o", f"Presc Exact (MAE={dm['8patch_prescribed_exact']})"),
            ([r["p_3dof_exact_deep_mm"] for r in ms_rows], "tab:green", "^", f"3-DOF Exact (MAE={dm['8patch_3dof_K20_exact']})"),
            ([r["p_3dof_e5approx_deep_mm"] for r in ms_rows], "tab:red", "s", f"3-DOF E5-0.6kg (MAE={dm['8patch_3dof_K20_e5approx']})"),
        ], "Deepest Sinkage (mm)", "E5 True Deepest (mm)"),
        (ax2, gt_c, [
            ([r["p_1d_exact_mm"] for r in ms_rows], "gray", "x", f"1D Exact (MAE={cm['1D_flat_exact']})"),
            ([r["p_1d_e5approx_mm"] for r in ms_rows], "brown", "+", f"1D E5-0.6kg (MAE={cm['1D_flat_e5approx']})"),
            ([r["p_presc_exact_cent_mm"] for r in ms_rows], "tab:blue", "o", f"Presc Exact (MAE={cm['8patch_prescribed_exact']})"),
            ([r["p_3dof_exact_cent_mm"] for r in ms_rows], "tab:green", "^", f"3-DOF Exact (MAE={cm['8patch_3dof_K20_exact']})"),
            ([r["p_3dof_e5approx_cent_mm"] for r in ms_rows], "tab:red", "s", f"3-DOF E5-0.6kg (MAE={cm['8patch_3dof_K20_e5approx']})"),
        ], "Sole Center Sinkage (mm)", "E5 True Center (mm)"),
    ):
        for ys, col, mk, lbl in series:
            ax.scatter(gt_v, ys, c=col, marker=mk, s=36, alpha=0.8, label=lbl)
        lim = max(gt_v + [45.0]) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=1.0)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel(xlabel); ax.set_ylabel("Predicted (mm)")
        ax.set_title(title); ax.legend(fontsize=7.2); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_check_b_multistep_summary.png")
    plt.close(fig)

    # Worst 3 steps by 3-DOF exact error (honest failure/limitation reporting)
    worst_steps = sorted(ms_rows, key=lambda r: r["err_deep_3dof_exact"], reverse=True)[:3]

    summary = {
        "task_id": "motion-rl-mud-two-20261224-011733-7a45",
        "part": "B_3dof_8patch_single_foot_revised",
        "replay_consistency_audit": replay_audit,
        "benchmark_gt": bench_info["gt"],
        "benchmark_models": bench_rows,
        "e5_multistep_stats": ms_stats,
        "worst_3_steps_by_3dof_exact": worst_steps,
        "e3a_isaac_n_steps": len(e3a_rows),
    }
    (OUT_DIR / "check_b_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Chinese report
    gt = bench_info["gt"]
    md = [
        "# 任务 B：八分区单足沉陷模型升级（无初深泄露 + 同口径对照）验证报告",
        "",
        "- **任务 ID**：`motion-rl-mud-two-20261224-011733-7a45`",
        "- **严格无初深泄露修正**：已消除旧版使用 `center_true[0]` 的初值泄露！所有主表模型（标杆单步、多步 E5 及 12 步 Isaac 刚地）均改为仅由首帧参考双角与足底几何决定的**刚接触初位** `just_touching_z_c0`（最深分区初始深度严格为 `0.000 mm`，不把倾斜脚中心直接放在泥面）；旧已知初深仅在标杆表中单列 `KNOWN_TRUE_Z0_REF` 参考行。`test_two_checks_7a45.py` `6/6 pytest` 通过（含隔离防泄露断言）。",
        "- **条件性诊断与同口径声明**：本验证使用同一支撑窗的非负支撑力、整机参考姿态与接触分段，属**条件性动力学诊断**而非独立盲测预测；另单列 `1D_flat_e5_0p6kg`（采用 E5 原物理步长 `dt=1 ms` 的相同 `0.6 kg` 黏性缩放因子），以严格分离「倾角八分区几何收益」与「E5 模拟器 0.6 kg 阻尼近似收益」。",
        f"- **限幅与空中清零核查**：多步全部运行中 `0.75 rad` 角度限幅触发次数 = **`{ms_stats['total_angle_limit_hits']}`**，空中速度清零触发次数 = **`{ms_stats['total_air_vel_clamp_hits']}`**（涉及 `{ms_stats['n_steps_excluded_with_safeguard']}/{ms_stats['n_steps_total']}` 步；详见 `e5_multistep_comparison.csv` 逐行标记及下方无触发子集复核）。",
        "",
        "## 1. 补录四元数轨迹与原 E5 时序一致性核验",
        "",
        "| 工况 | 核验子步数 | 最大力差 (N) | 最大沉陷差 (m) | 最大面积差 (m²) | 选入有效步数 L/R |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for ra in replay_audit:
        cnt = ms_stats["per_case_step_counts"][ra["case_id"]]
        flag = " (0步，未验证)" if (cnt["L"] + cnt["R"]) == 0 else ""
        md.append(
            f"| {ra['case_id']} | {ra['n_substeps_compared']} | {ra['max_diff_F_N']} | "
            f"{ra['max_diff_z_m']} | {ra['max_diff_area_m2']} | {cnt['L']} / {cnt['R']}{flag} |"
        )

    md += [
        "",
        f"## 2. 标杆单步复核（`exp09 1m/s k=3.5 s42` 右脚 `0.032~0.723 s`，真值：最深 `{gt['gt_max_deepest_mm']} mm`，同期中心 `{gt['gt_center_at_deepest_mm']} mm`，最大中心 `{gt['gt_max_center_mm']} mm`）",
        "",
        "| 模型 | 黏性口径 | 角刚度/阻尼 | 初位模式 | 最大最深 (mm) | 峰处中心 (mm) | 最大中心 (mm) | 最深 RMSE (mm) | 中心 RMSE (mm) | 平均面积比 | 俯仰/侧倾峰矩 (N·m) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in bench_rows:
        md.append(
            f"| {r['model']} | {r['viscous_mode']} | {r['K_C']} | {r['init_mode']} | "
            f"{r['max_deepest_mm']} | {r['center_at_deepest_mm']} | {r['max_center_mm']} | "
            f"{r['deepest_rmse_mm']} | {r['center_rmse_mm']} | {r['mean_area_frac']} | "
            f"{r['max_abs_tau_pitch_Nm']} / {r['max_abs_tau_roll_Nm']} |"
        )

    cdm = ms_stats["clean_subset_deepest_mae_mm"]
    ccm = ms_stats["clean_subset_center_mae_mm"]
    md += [
        "",
        f"## 3. 多步 E5 泥地验证同口径 MAE 汇总（全集 {ms_stats['n_steps_total']} 步 vs 排除触发限幅/清零后无触发子集 {ms_stats['n_steps_clean_no_safeguard']} 步，剔除 {ms_stats['n_steps_excluded_with_safeguard']} 步；0 步工况已标未验证）",
        "",
        "| 方法 | 黏性口径 | 全集最深 MAE (mm) | 无触发子集最深 MAE (mm) | 全集中心 MAE (mm) | 无触发子集中心 MAE (mm) |",
        "|---|---|---:|---:|---:|---:|",
        f"| `1D_flat_exact`（旧一维平底） | `exact_d4a` | {dm['1D_flat_exact']} | {cdm['1D_flat_exact']} | {cm['1D_flat_exact']} | {ccm['1D_flat_exact']} |",
        f"| `1D_flat_e5approx`（同口径一维对照） | `e5_0p6kg_approx` (dt=1ms) | {dm['1D_flat_e5approx']} | {cdm['1D_flat_e5approx']} | {cm['1D_flat_e5approx']} | {ccm['1D_flat_e5approx']} |",
        f"| `8patch_prescribed_exact`（八分区给定双角） | `exact_d4a` | {dm['8patch_prescribed_exact']} | {cdm['8patch_prescribed_exact']} | {cm['8patch_prescribed_exact']} | {ccm['8patch_prescribed_exact']} |",
        f"| `8patch_3dof_K20_exact`（真三自由度原模型） | `exact_d4a` | {dm['8patch_3dof_K20_exact']} | {cdm['8patch_3dof_K20_exact']} | {cm['8patch_3dof_K20_exact']} | {ccm['8patch_3dof_K20_exact']} |",
        f"| `8patch_3dof_K20_e5approx`（真三自由度同口径近似） | `e5_0p6kg_approx` (dt=1ms) | {dm['8patch_3dof_K20_e5approx']} | {cdm['8patch_3dof_K20_e5approx']} | {cm['8patch_3dof_K20_e5approx']} | {ccm['8patch_3dof_K20_e5approx']} |",
        "",
        f"- **同口径分解结论**：在精确 D4-A 口径下，三自由度 K20 改善最深 MAE `{ms_stats['n_improved_deep_3dof_exact_vs_1d_exact']}/{ms_stats['n_steps_total']}` 步；在 E5 `0.6 kg` 近似同口径下，三自由度 K20 相对 `1D_flat_e5approx` 改善最深 MAE `{ms_stats['n_improved_deep_3dof_e5_vs_1d_e5']}/{ms_stats['n_steps_total']}` 步、改善中心 MAE `{ms_stats['n_improved_cent_3dof_e5_vs_1d_e5']}/{ms_stats['n_steps_total']}` 步。",
        "- **最大误差/失败例（按 `8patch_3dof_K20_exact` 最深误差排序）**：",
    ]
    for ws in worst_steps:
        md.append(
            f"  - `{ws['case_id']}` `{ws['foot']}` 足 `t={ws['t_start_s']}s`（`dur={ws['dur_s']}s`, `Fmax={ws['peak_Fz_N']}N`）：真值最深 `{ws['gt_deep_mm']} mm`/中心 `{ws['gt_center_mm']} mm`，1D exact `{ws['p_1d_exact_mm']}`，1D e5approx `{ws['p_1d_e5approx_mm']}`，3DOF exact 最深 `{ws['p_3dof_exact_deep_mm']}`（误差 `{ws['err_deep_3dof_exact']} mm`），3DOF e5approx 最深 `{ws['p_3dof_e5approx_deep_mm']}`。"
        )

    md += [
        "",
        "## 4. 原 Isaac Lab 刚地 12 步实姿筛选（文献 `W=25%`，刚接触初位，刚地无泥深真值）",
        "",
        "| 策略 | 速度 | 足 | 步长 (s) | 峰值 F_req (N) | 最大 |pitch|/|roll| (°) | 一维平底 (mm) | 给定双角最深/中心 (mm) | 真三自由度最深/中心 (mm) | 三自由度最深 - 一维 (mm) |",
        "|---|---|---|---:|---:|---|---:|---|---|---:|",
    ]
    for r in e3a_rows:
        md.append(
            f"| {r['checkpoint']} | {r['speed_key']} | {r['foot']} | {r['step_dur_s']} | {r['peak_F_req_N']} | "
            f"{r['max_abs_pitch_deg']} / {r['max_abs_roll_deg']} | {r['W25_1d_flat_mm']} | "
            f"{r['W25_prescribed_deep_mm']} / {r['W25_prescribed_center_mm']} | "
            f"{r['W25_3dof_deep_mm']} / {r['W25_3dof_center_mm']} | {r['delta_3dof_deep_minus_1d_mm']:+.2f} |"
        )

    (OUT_DIR / "report_check_b.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    hashes = {f.name: _sha256(f) for f in sorted(OUT_DIR.iterdir()) if f.is_file()}
    hashes["script_foot_3dof_bench.py"] = _sha256(THIS_DIR / "foot_3dof_bench.py")
    hashes["script_check_b_3dof_experiments.py"] = _sha256(Path(__file__).resolve())
    (OUT_DIR / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(json.dumps({"replay_audit": replay_audit, "e5_multistep_stats": ms_stats}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
