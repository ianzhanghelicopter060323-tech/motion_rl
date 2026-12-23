"""E3b CLI runner: G1 single-foot free vertical sinkage bearing boundary analysis.

Reads real server E3a outputs from:
    <input_dir>/{exp09_m699,exp10_m399}/manifest.json
and runs:
  1. Per-foot clean load extraction (startup spikes separated, full-step segmentation,
     other-body collisions filtered, backward-diff Newton closure & F_req check)
  2. Static immediate-bearing screening (alpha_min vs literature Table S1)
  3. 1D dynamic free-sinkage time-history bench (gravity counted once, tilted sole area):
     - Literature Table S1 sets (W=25%, 35%, 45%) strictly separated
     - Extrapolated strength scan with critical-boundary refinement
     - Hard-bottom control group (strictly separated, never self-bearing)
     - Assumed contralateral push->retract suction perturbation (0x / 1x / 1.5x, E2 unverified)
     - Time-step convergence check (1.0 / 0.5 / 0.25 ms)
  4. Saves CSVs, JSON summary, diagnostic plots, and Chinese Markdown report to <output_dir>.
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

from free_sinkage_bench import (
    FreeSinkageResult,
    run_free_sinkage_1d,
    scale_mud_strength,
    static_alpha_min,
)
from load_extractor import (
    G1SoleGeometry,
    build_assumed_contralateral_suction_pulse,
    extract_g1_load_profile,
)
from params import TABLE_S1_VERTICAL, UnresolvedAssumptions

DEFAULT_INPUT_DIR = Path("/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E3a_server_loads")
DEFAULT_OUTPUT_DIR = Path("/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E3b_bearing")
CHECKPOINTS = ("exp09_m699", "exp10_m399")
SPEED_KEYS = ("steady_0.5", "steady_1", "steady_2")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _discover_inputs(input_dir: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Locate manifest.json and steady_{0.5,1,2}.npz files for both checkpoints."""
    items: List[Dict[str, Any]] = []
    missing: List[str] = []
    for ckpt in CHECKPOINTS:
        cdir = input_dir / ckpt
        manifest_p = cdir / "manifest.json"
        if not manifest_p.exists():
            missing.append(str(manifest_p))
            continue
        for sk in SPEED_KEYS:
            npz_p = cdir / f"{sk}.npz"
            meta_p = cdir / f"{sk}_meta.json"
            if not npz_p.exists() or not meta_p.exists():
                missing.append(str(npz_p))
                continue
            items.append({
                "checkpoint": ckpt,
                "speed_key": sk,
                "npz_path": npz_p,
                "meta_path": meta_p,
                "manifest_path": manifest_p,
            })
    return items, missing


def _select_worst_step(complete_steps: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Select the most demanding complete clean stance step (max vertical impulse)."""
    if not complete_steps:
        return None
    return max(complete_steps, key=lambda st: (st["impulse_Ns"], st["peak_F_req_N"]))


def _refine_critical_scale(
    step: Dict[str, Any],
    base_params,
    sole: G1SoleGeometry,
    assump: UnresolvedAssumptions,
    z_max_m: float,
    m_bench_kg: float,
    dt_s: float = 5e-4,
    coarse_ks: Tuple[float, ...] = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0),
    n_bisect: int = 6,
) -> Tuple[List[Tuple[float, FreeSinkageResult, Dict[str, np.ndarray]]], Optional[float]]:
    """Scan extrapolated strength scale_k and refine around max_sinkage == z_max_m."""
    t_loc = step["t_local_s"]
    F_req = step["F_req_rigid_N"]
    cos_t = step["cos_tilt"]

    results: List[Tuple[float, FreeSinkageResult, Dict[str, np.ndarray]]] = []
    for k in coarse_ks:
        p_k = scale_mud_strength(base_params, k, "scan")
        res, tr = run_free_sinkage_1d(
            t_loc, F_req, p_k,
            area_m2=sole.flat_area,
            assumptions=assump,
            z_max_allowed_m=z_max_m,
            hard_bottom_z_m=None,
            m_bench_kg=m_bench_kg,
            dt_s=dt_s,
            group_type="extrapolated",
            scale_k=k,
            area_scale_series=cos_t,
        )
        results.append((k, res, tr))

    # Bracket critical crossing where max_sinkage drops from > z_max_m to <= z_max_m
    k_lo, k_hi = None, None
    for idx in range(len(results) - 1):
        z0 = results[idx][1].max_sinkage_m
        z1 = results[idx + 1][1].max_sinkage_m
        if z0 > z_max_m >= z1:
            k_lo, k_hi = results[idx][0], results[idx + 1][0]
            break

    k_crit = None
    if k_lo is not None and k_hi is not None:
        lo, hi = k_lo, k_hi
        for b in range(n_bisect):
            mid = 0.5 * (lo + hi)
            p_m = scale_mud_strength(base_params, mid, f"refine{b}")
            res_m, tr_m = run_free_sinkage_1d(
                t_loc, F_req, p_m,
                area_m2=sole.flat_area,
                assumptions=assump,
                z_max_allowed_m=z_max_m,
                hard_bottom_z_m=None,
                m_bench_kg=m_bench_kg,
                dt_s=dt_s,
                group_type="extrapolated",
                scale_k=mid,
                area_scale_series=cos_t,
            )
            results.append((mid, res_m, tr_m))
            if res_m.max_sinkage_m > z_max_m:
                lo = mid
            else:
                hi = mid
        k_crit = round(0.5 * (lo + hi), 4)

    results.sort(key=lambda item: item[0])
    return results, k_crit


def run_e3b_pipeline(
    input_dir: Path,
    output_dir: Path,
    z_max_m: float = 0.040,
    hard_bottom_z_m: float = 0.025,
    startup_window_s: float = 1.0,
) -> Dict[str, Any]:
    items, missing = _discover_inputs(input_dir)
    if missing:
        raise FileNotFoundError(
            f"E3a server data incomplete under {input_dir}. Missing: {missing}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    sole = G1SoleGeometry()
    assump = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)

    load_rows: List[Dict[str, Any]] = []
    static_rows: List[Dict[str, Any]] = []
    dynamic_rows: List[Dict[str, Any]] = []
    dt_conv_rows: List[Dict[str, Any]] = []
    crit_summary: Dict[str, Any] = {}

    plot_boundary_data: Dict[str, Any] = {}
    plot_trace_data: Optional[Dict[str, Any]] = None

    for item in items:
        ckpt = item["checkpoint"]
        sk = item["speed_key"]
        tag = f"{ckpt}/{sk}"
        data_hdr = np.load(item["npz_path"])
        n_envs = int(data_hdr["valid"].shape[1])

        # Extract across all valid envs, pick env with most complete clean steps (tie-break: lowest Newton RMS)
        env_profiles = []
        for eidx in range(n_envs):
            if np.any(data_hdr["valid"][:, eidx]):
                env_profiles.append(
                    extract_g1_load_profile(
                        item["npz_path"], item["meta_path"],
                        env_idx=eidx, startup_window_s=startup_window_s,
                    )
                )
        if not env_profiles:
            continue

        best_prof = max(
            env_profiles,
            key=lambda pr: (
                pr["summary"]["n_complete_clean_steps_L"] + pr["summary"]["n_complete_clean_steps_R"],
                -pr["summary"]["newton_bwd_rms_steady_N"],
            ),
        )
        s = dict(best_prof["summary"])
        s["checkpoint"] = ckpt
        s["speed_key"] = sk
        s["n_valid_envs"] = len(env_profiles)
        load_rows.append(s)

        worst_step = _select_worst_step(best_prof["complete_steps"])
        if worst_step is None:
            continue

        m_bench = float(s["total_mass_kg"])
        # Design load (steady p95 & worst-step peak) vs actual time history F_req(t)
        F_design_p95 = float(s["steady_p95_Fz_stance_N"])
        F_design_peak = float(worst_step["peak_F_req_N"])
        S_eff_min = sole.flat_area * float(worst_step["min_cos_tilt"])

        # 1) Static immediate-bearing screening
        for w_pct, lit_p in TABLE_S1_VERTICAL.items():
            a_min_p95 = static_alpha_min(F_design_p95, sole.flat_area, z_max_m, assump.Lc, lit_p.n)
            a_min_peak = static_alpha_min(F_design_peak, sole.flat_area, z_max_m, assump.Lc, lit_p.n)
            a_min_tilt = static_alpha_min(F_design_peak, S_eff_min, z_max_m, assump.Lc, lit_p.n)
            static_rows.append({
                "checkpoint": ckpt,
                "speed_key": sk,
                "W_pct": w_pct,
                "lit_alpha_Pa": lit_p.alpha,
                "lit_n": lit_p.n,
                "F_design_p95_N": round(F_design_p95, 3),
                "F_design_peak_N": round(F_design_peak, 3),
                "alpha_min_p95_Pa": round(a_min_p95, 2),
                "alpha_min_peak_Pa": round(a_min_peak, 2),
                "alpha_min_peak_tilted_Pa": round(a_min_tilt, 2),
                "ratio_needed_over_lit_peak": round(a_min_peak / lit_p.alpha, 3),
            })

        t_loc = worst_step["t_local_s"]
        F_req = worst_step["F_req_rigid_N"]
        cos_t = worst_step["cos_tilt"]

        def _append_dyn(res: FreeSinkageResult, suction_mult: float, note: str) -> None:
            dynamic_rows.append({
                "checkpoint": ckpt,
                "speed_key": sk,
                "step_foot": worst_step["foot"],
                "step_duration_s": worst_step["duration_s"],
                "step_peak_F_req_N": worst_step["peak_F_req_N"],
                "param_name": res.param_name,
                "group_type": res.group_type,
                "scale_k": res.scale_k,
                "suction_mult_assumed": suction_mult,
                "dt_s": res.dt_s,
                "max_sinkage_m": res.max_sinkage_m,
                "margin_Mz_m": res.margin_Mz_m,
                "end_sink_vel_mps": res.end_sink_vel_mps,
                "hard_bottom_hit": res.hard_bottom_hit,
                "hard_bottom_max_force_N": res.hard_bottom_max_force_N,
                "exceeded_z_max": res.exceeded_z_max,
                "exceed_time_s": res.exceed_time_s,
                "load_track_rmse_N": res.load_track_rmse_N,
                "region": res.region,
                "note": note,
            })

        # 2) Literature Table S1 sets (strictly separated)
        lit_traces = {}
        for w_pct, lit_p in TABLE_S1_VERTICAL.items():
            res_l, tr_l = run_free_sinkage_1d(
                t_loc, F_req, lit_p,
                area_m2=sole.flat_area, assumptions=assump,
                z_max_allowed_m=z_max_m, hard_bottom_z_m=None,
                m_bench_kg=m_bench, dt_s=5e-4,
                group_type="literature", scale_k=1.0, area_scale_series=cos_t,
            )
            _append_dyn(res_l, 0.0, f"Table_S1_W{w_pct}_free")
            lit_traces[w_pct] = (res_l, tr_l)

        # 3) Hard-bottom control group (literature W=25% with rigid floor at hard_bottom_z_m)
        res_hb, tr_hb = run_free_sinkage_1d(
            t_loc, F_req, TABLE_S1_VERTICAL[25],
            area_m2=sole.flat_area, assumptions=assump,
            z_max_allowed_m=z_max_m, hard_bottom_z_m=hard_bottom_z_m,
            m_bench_kg=m_bench, dt_s=5e-4,
            group_type="hard_bottom_control", scale_k=1.0, area_scale_series=cos_t,
        )
        _append_dyn(res_hb, 0.0, f"HardBottomControl_z={hard_bottom_z_m}m_NOT_self_bearing")

        # 4) Extrapolated strength scan + critical boundary refinement (based on W=25%)
        scan_list, k_crit = _refine_critical_scale(
            worst_step, TABLE_S1_VERTICAL[25], sole, assump, z_max_m, m_bench, dt_s=5e-4
        )
        for k_val, res_k, _ in scan_list:
            _append_dyn(res_k, 0.0, "Extrapolated_W25_scaled")

        crit_summary[tag] = {
            "k_crit_W25": k_crit,
            "alpha_crit_Pa": round(k_crit * TABLE_S1_VERTICAL[25].alpha, 2) if k_crit is not None else None,
            "lit_W25_max_sinkage_m": lit_traces[25][0].max_sinkage_m,
            "lit_W25_region": lit_traces[25][0].region,
            "hard_bottom_max_force_N": res_hb.hard_bottom_max_force_N,
        }
        plot_boundary_data[tag] = {
            "ks": [x[0] for x in scan_list],
            "max_zs": [x[1].max_sinkage_m for x in scan_list],
            "k_crit": k_crit,
            "lit_W25_z": lit_traces[25][0].max_sinkage_m,
            "hb_z": res_hb.max_sinkage_m,
        }

        # 5) Assumed contralateral suction perturbation (0x / 1x / 1.5x, explicitly E2 unverified)
        k_pert = max(2.0, round(k_crit * 1.25, 2)) if k_crit is not None else 4.0
        p_pert = scale_mud_strength(TABLE_S1_VERTICAL[25], k_pert, "suction_pert")
        suction_traces = {}
        for sm in (0.0, 1.0, 1.5):
            pulse = build_assumed_contralateral_suction_pulse(
                t_loc, worst_step["contra_in_contact"],
                sigma_Y_Pa=TABLE_S1_VERTICAL[25].sigma_Y_table,
                sole_area_m2=sole.flat_area,
                multiplier=sm,
            )
            res_s, tr_s = run_free_sinkage_1d(
                t_loc, F_req + pulse, p_pert,
                area_m2=sole.flat_area, assumptions=assump,
                z_max_allowed_m=z_max_m, hard_bottom_z_m=None,
                m_bench_kg=m_bench, dt_s=5e-4,
                group_type="extrapolated", scale_k=k_pert, area_scale_series=cos_t,
            )
            _append_dyn(res_s, sm, f"Assumed_E2_unverified_suction_{sm}x")
            suction_traces[sm] = (res_s, tr_s)

        # 6) Step-size convergence check (1.0 / 0.5 / 0.25 ms)
        dt_zs = {}
        for dt_test in (1e-3, 5e-4, 2.5e-4):
            res_dt, _ = run_free_sinkage_1d(
                t_loc, F_req, p_pert,
                area_m2=sole.flat_area, assumptions=assump,
                z_max_allowed_m=z_max_m, hard_bottom_z_m=None,
                m_bench_kg=m_bench, dt_s=dt_test,
                group_type="extrapolated", scale_k=k_pert, area_scale_series=cos_t,
            )
            dt_zs[dt_test] = res_dt.max_sinkage_m
            dt_conv_rows.append({
                "checkpoint": ckpt,
                "speed_key": sk,
                "scale_k": k_pert,
                "dt_ms": round(dt_test * 1000.0, 3),
                "max_sinkage_m": res_dt.max_sinkage_m,
                "end_sink_vel_mps": res_dt.end_sink_vel_mps,
                "load_track_rmse_N": res_dt.load_track_rmse_N,
            })

        if plot_trace_data is None or (ckpt == "exp10_m399" and sk == "steady_1"):
            plot_trace_data = {
                "tag": tag,
                "lit_W25": lit_traces[25][1],
                "hb": tr_hb,
                "suction_0x": suction_traces[0.0][1],
                "suction_1x": suction_traces[1.0][1],
                "suction_15x": suction_traces[1.5][1],
                "k_pert": k_pert,
            }

    # Save CSVs & JSON
    _write_csv(output_dir / "e3b_load_summary.csv", load_rows)
    _write_csv(output_dir / "e3b_static_screening.csv", static_rows)
    _write_csv(output_dir / "e3b_dynamic_sinkage_results.csv", dynamic_rows)
    _write_csv(output_dir / "e3b_dt_convergence.csv", dt_conv_rows)

    # Plots
    if plot_boundary_data:
        fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
        for tag, d in plot_boundary_data.items():
            ax.plot(d["ks"], [z * 1000.0 for z in d["max_zs"]], marker="o", ms=3.5, label=f"{tag} (k_crit={d['k_crit']})")
        ax.axhline(z_max_m * 1000.0, color="red", ls="--", lw=1.3, label=f"z_max={z_max_m*1000:.0f} mm")
        ax.axhline(hard_bottom_z_m * 1000.0, color="gray", ls=":", lw=1.2, label=f"Hard-bottom ref={hard_bottom_z_m*1000:.0f} mm")
        ax.axvline(1.0, color="black", ls="-.", lw=1.0, label="Literature W=25% (k=1.0)")
        ax.set_xlabel("Strength Scale k (x Table S1 W=25%, Extrapolated for k>1)")
        ax.set_ylabel("Max Single-Foot Free Sinkage (mm)")
        ax.set_title("E3b G1 Single-Foot Free Sinkage Boundary (Literature vs Extrapolated)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, ncol=2)
        fig.tight_layout()
        fig.savefig(output_dir / "fig_e3b_bearing_boundary.png")
        plt.close(fig)

    if plot_trace_data is not None:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.2), dpi=160, sharex=True)
        tr0 = plot_trace_data["suction_0x"]
        tr1 = plot_trace_data["suction_1x"]
        tr15 = plot_trace_data["suction_15x"]
        tr_lit = plot_trace_data["lit_W25"]
        tr_hb = plot_trace_data["hb"]
        kp = plot_trace_data["k_pert"]

        ax1.plot(tr0["t_s"], tr0["F_load_N"], "k-", lw=1.6, label="F_req rigid (0x suction)")
        ax1.plot(tr1["t_s"], tr1["F_load_N"], "b--", lw=1.2, label="F_req + Assumed 1.0x suction (E2 unverified)")
        ax1.plot(tr15["t_s"], tr15["F_load_N"], "m:", lw=1.2, label="F_req + Assumed 1.5x suction (E2 unverified)")
        ax1.plot(tr_hb["t_s"], tr_hb["F_hard_N"], "r-", lw=1.1, label="Hard-bottom reaction (W=25% control)")
        ax1.set_ylabel("Force (N)")
        ax1.set_title(f"E3b Representative Stance Step Time History ({plot_trace_data['tag']})")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=7.5)

        ax2.plot(tr_lit["t_s"], tr_lit["z_m"] * 1000.0, "r-", lw=1.4, label="Literature W=25% (free)")
        ax2.plot(tr_hb["t_s"], tr_hb["z_m"] * 1000.0, "gray", ls="--", lw=1.2, label="Hard-bottom control (NOT self-bearing)")
        ax2.plot(tr0["t_s"], tr0["z_m"] * 1000.0, "g-", lw=1.5, label=f"Extrapolated k={kp} (0x suction)")
        ax2.plot(tr1["t_s"], tr1["z_m"] * 1000.0, "b--", lw=1.2, label=f"Extrapolated k={kp} (Assumed 1.0x suction)")
        ax2.plot(tr15["t_s"], tr15["z_m"] * 1000.0, "m:", lw=1.2, label=f"Extrapolated k={kp} (Assumed 1.5x suction)")
        ax2.axhline(z_max_m * 1000.0, color="red", ls=":", lw=1.0, label=f"z_max={z_max_m*1000:.0f} mm")
        ax2.set_xlabel("Stance Local Time (s)")
        ax2.set_ylabel("Sinkage z (mm)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=7.5, ncol=2)
        fig.tight_layout()
        fig.savefig(output_dir / "fig_e3b_time_history.png")
        plt.close(fig)

    summary_payload = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "z_max_allowed_m": z_max_m,
        "hard_bottom_z_m": hard_bottom_z_m,
        "sole_geometry_m": {
            "x_min": sole.x_min, "x_max": sole.x_max,
            "y_half": sole.y_half, "z_sole": sole.z_sole,
            "flat_area_m2": sole.flat_area,
        },
        "n_cases_processed": len(load_rows),
        "critical_boundary_summary": crit_summary,
    }
    (output_dir / "e3b_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write concise Chinese Markdown report
    lines = [
        "# E3b 单足自由垂向沉陷承载边界分析报告",
        "",
        f"- **输入目录**：`{input_dir}`",
        f"- **输出目录**：`{output_dir}`",
        f"- **官方 G1 足底几何**（`ankle_roll_link/Cube` 踝系）：`x=[-0.06563756, +0.13747166] m`, `y=±0.03273462 m`, `z_sole=-0.034424 m`, 平底面积 `0.013297407 m²`（倾斜投影按足姿 `cos(tilt)` 折减）。",
        f"- **沉陷限值**：`z_max = {z_max_m*1000:.1f} mm`；硬底对照组高度 `z_hard = {hard_bottom_z_m*1000:.1f} mm`（严格单列，不计入泥浆自承载）。",
        "",
        "## 1. 载荷提取与牛顿闭合核查（起步峰值单列、整步分割、滤除其他碰撞）",
        "",
        "| Checkpoint | Speed | 质量 (kg) | 起步峰值 L/R (N) | 稳态峰值 L/R (N) | 稳态 P95 (N) | 整步数 L/R | 其他碰撞步 | 牛顿后向差分 RMS (N) | F_req 核对 RMS (N) | 最小 cos(tilt) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in load_rows:
        lines.append(
            f"| {r['checkpoint']} | {r['speed_key']} | {r['total_mass_kg']} | "
            f"{r['startup_max_Fz_L_N']}/{r['startup_max_Fz_R_N']} | "
            f"{r['steady_max_Fz_L_N']}/{r['steady_max_Fz_R_N']} | "
            f"{r['steady_p95_Fz_stance_N']} | "
            f"{r['n_complete_clean_steps_L']}/{r['n_complete_clean_steps_R']} | "
            f"{r['other_collision_substeps']} | {r['newton_bwd_rms_steady_N']} | "
            f"{r['F_req_vs_foot_rms_N']} | {r['min_stance_cos_tilt']} |"
        )

    lines += [
        "",
        "## 2. 文献原参数（Table S1）vs 外推临界承载边界（重力仅计一次）",
        "",
        "| Case | 文献 W=25% 自由最大沉陷 (m) | 文献 W=25% 判定 | 硬底对照最大硬底力 (N) | 外推临界倍数 k_crit (x W=25%) | 外推临界 alpha_crit (Pa) |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for tag, cs in crit_summary.items():
        lines.append(
            f"| {tag} | {cs['lit_W25_max_sinkage_m']} | {cs['lit_W25_region']} | "
            f"{cs['hard_bottom_max_force_N']} | {cs['k_crit_W25']} | {cs['alpha_crit_Pa']} |"
        )

    lines += [
        "",
        "## 3. 对侧吸力扰动说明（显式假设，非 E2 验证值）",
        "",
        "- 因 E2 吸力阶段尚未验收（`证据不足`），本报告中的对侧入泥→拔出吸力脉冲（`0x / 1.0x / 1.5x`）严格标注为 **`Assumed (E2 unverified)`** 灵敏度扰动组，仅用于评估后足拔出吸力对前足所需承载力 `F_req(t)` 的上界影响，不得视为实测验证吸力。",
        "- 完整静态初筛表、全量动态扫描表与时间步长收敛（`1.0 / 0.5 / 0.25 ms`）见同目录 `e3b_*.csv` 及对比图 `fig_e3b_*.png`。",
    ]
    (output_dir / "report_e3b_bearing.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run E3b G1 single-foot free vertical sinkage analysis.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--z-max-m", type=float, default=0.040)
    parser.add_argument("--hard-bottom-z-m", type=float, default=0.025)
    parser.add_argument("--startup-window-s", type=float, default=1.0)
    args = parser.parse_args()

    res = run_e3b_pipeline(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        z_max_m=args.z_max_m,
        hard_bottom_z_m=args.hard_bottom_z_m,
        startup_window_s=args.startup_window_s,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
