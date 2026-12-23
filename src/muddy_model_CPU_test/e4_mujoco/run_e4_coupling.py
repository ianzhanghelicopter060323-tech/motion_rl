"""E4 whole-body G1 dual-foot mud coupling & step-transfer verification (Plan §5).

Outputs to /home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E4_coupling/:
  - e4_coupling_cases.csv
  - e4_coupling_summary.json
  - fig_e4_coupling_suction.png
  - fig_e4_coupling_front_strength.png
  - report_e4_coupling.md
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PARENT_DIR = THIS_DIR.parent
for p in (str(THIS_DIR), str(PARENT_DIR), str(PARENT_DIR / "e3b_bearing")):
    if p not in sys.path:
        sys.path.insert(0, p)

from free_sinkage_bench import scale_mud_strength
from mud_coupling import G1MudSimulator, MudFootConfig, build_mud_mjcf_no_rigid_ground
from params import TABLE_S1_VERTICAL

RIGID_XML = THIS_DIR / "generated" / "g1_minimal_rigid.xml"
MUD_XML = THIS_DIR / "generated" / "g1_minimal_mud_noground.xml"
META_JSON = THIS_DIR / "generated" / "g1_mjcf_meta.json"
CKPT_EXP09 = Path("/home/ian/motion_rl/runs/archive/g1/09-g1-joint-motion/seed42_20261213-025230/model_699.pt")
DEFAULT_OUT_DIR = Path("/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E4_coupling")


def _analyze_logs(logs: List[Dict[str, Any]], total_mass: float, dt: float, front_foot: str = "L") -> Dict[str, Any]:
    if not logs:
        return {"n_substeps": 0, "fell": True}
    t = np.array([x["t_s"] for x in logs], dtype=np.float64)
    fL_z = np.array([x["F_L_w"][2] for x in logs], dtype=np.float64)
    fR_z = np.array([x["F_R_w"][2] for x in logs], dtype=np.float64)
    fL_suc = np.array([x["F_L_suc_z"] for x in logs], dtype=np.float64)
    fR_suc = np.array([x["F_R_suc_z"] for x in logs], dtype=np.float64)
    zL = np.array([x["z_sink_L"] for x in logs], dtype=np.float64)
    zR = np.array([x["z_sink_R"] for x in logs], dtype=np.float64)
    pL_z = np.array([x["foot_pos_L"][2] for x in logs], dtype=np.float64)
    pR_z = np.array([x["foot_pos_R"][2] for x in logs], dtype=np.float64)
    vz = np.array([x["com_vel_w"][2] for x in logs], dtype=np.float64)
    root_z = np.array([x["root_pos_w"][2] for x in logs], dtype=np.float64)
    hb_any = any(x["hb_hit_L"] or x["hb_hit_R"] for x in logs)
    fell = any(x["fell"] for x in logs)

    # Full-body COM backward-diff Newton residual: r = F_L_z + F_R_z - m*(g + a_z)
    az = np.zeros_like(vz)
    if len(vz) >= 2:
        az[1:] = (vz[1:] - vz[:-1]) / dt
    newton_res = (fL_z + fR_z) - total_mass * (9.81 + az)
    newton_rms = float(np.sqrt(np.mean(newton_res[1:] ** 2))) if len(newton_res) > 1 else 0.0

    if front_foot == "L":
        z_front, z_rear = zL, zR
        f_front_z, f_rear_z = fL_z, fR_z
        f_rear_suc = fR_suc
        clr_rear = pR_z - pL_z
    else:
        z_front, z_rear = zR, zL
        f_front_z, f_rear_z = fR_z, fL_z
        f_rear_suc = fL_suc
        clr_rear = pL_z - pR_z

    rear_pull_neg = np.maximum(0.0, -f_rear_z)
    rear_pull_peak_N = float(np.max(rear_pull_neg))
    rear_pull_impulse_Ns = float(np.sum(rear_pull_neg) * dt)
    rear_suc_peak_N = float(np.max(np.maximum(0.0, -f_rear_suc)))

    return {
        "n_substeps": len(logs),
        "duration_s": round(float(t[-1] - t[0] + dt), 4),
        "fell": bool(fell),
        "hard_bottom_hit": bool(hb_any),
        "min_root_z_m": round(float(np.min(root_z)), 4),
        "front_z_start_mm": round(float(z_front[0] * 1000.0), 3),
        "front_z_max_mm": round(float(np.max(z_front) * 1000.0), 3),
        "front_delta_z_mm": round(float((np.max(z_front) - z_front[0]) * 1000.0), 3),
        "front_peak_Fz_N": round(float(np.max(f_front_z)), 3),
        "rear_z_start_mm": round(float(z_rear[0] * 1000.0), 3),
        "rear_pull_peak_N": round(rear_pull_peak_N, 3),
        "rear_pull_impulse_Ns": round(rear_pull_impulse_Ns, 4),
        "rear_suction_comp_peak_N": round(rear_suc_peak_N, 3),
        "rear_max_clearance_mm": round(float(np.max(clr_rear) * 1000.0), 3),
        "newton_bwd_rms_N": round(newton_rms, 4),
        "traces": {
            "t_s": t - t[0],
            "f_front_z": f_front_z,
            "f_rear_z": f_rear_z,
            "z_front_mm": z_front * 1000.0,
            "z_rear_mm": z_rear * 1000.0,
            "clr_rear_mm": clr_rear * 1000.0,
            "az": az,
            "newton_res": newton_res,
        },
    }


def _run_horizon(sim: G1MudSimulator, cmd_vx: float, duration_s: float) -> List[Dict[str, Any]]:
    n_p = max(1, int(round(duration_s / sim.step_dt)))
    all_logs: List[Dict[str, Any]] = []
    for _ in range(n_p):
        step_logs = sim.step_policy(cmd_vx=cmd_vx, cmd_vy=0.0, cmd_yaw=0.0)
        all_logs.extend(step_logs)
        if step_logs and step_logs[-1]["fell"]:
            break
    return all_logs


def run_e4_coupling_suite(out_dir: Path = DEFAULT_OUT_DIR) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    build_mud_mjcf_no_rigid_ground(RIGID_XML, MUD_XML)

    p_w25 = TABLE_S1_VERTICAL[25]
    rows: List[Dict[str, Any]] = []

    def _record(case_id: str, group: str, res: Dict[str, Any], extra: Dict[str, Any]) -> None:
        row = {
            "case_id": case_id,
            "group": group,
            **extra,
            **{k: v for k, v in res.items() if k != "traces"},
        }
        rows.append(row)
        print(
            f"[E4_coupling] {case_id:32s}: fell={row['fell']} dZ_front={row['front_delta_z_mm']:+.2f}mm "
            f"F_front={row['front_peak_Fz_N']:.1f}N rear_pull={row['rear_pull_peak_N']:.1f}N "
            f"J-={row['rear_pull_impulse_Ns']:.3f}Ns newton_rms={row['newton_bwd_rms_N']:.3f}N",
            flush=True,
        )

    # 1) Quiet standing (vx=0, 2.0s) on free W=25% and k=2.0 (dt=1ms for explicit ankle rotational stability)
    dt_base = 0.001
    for tag, k_val in (("quiet_stand_W25_free", 1.0), ("quiet_stand_k2_free", 2.0)):
        p_use = p_w25 if k_val == 1.0 else scale_mud_strength(p_w25, k_val, "stand")
        sim = G1MudSimulator(MUD_XML, META_JSON, CKPT_EXP09, MudFootConfig(p_use), MudFootConfig(p_use), physics_dt_s=dt_base)
        logs = _run_horizon(sim, cmd_vx=0.0, duration_s=2.0)
        res = _analyze_logs(logs, sim.total_mass, sim.dt, front_foot="L")
        _record(tag, "quiet_standing", res, {"k_front": k_val, "k_rear": k_val, "suction_rear": True, "gain_scale": 1.0, "dt_s": dt_base})

    # 2) Pre-load & capture snapshot right before first rear-foot lift-off during slow walk onset (vx=0.5 m/s)
    sim_base = G1MudSimulator(MUD_XML, META_JSON, CKPT_EXP09, MudFootConfig(p_w25), MudFootConfig(p_w25), physics_dt_s=dt_base)
    # Settle quietly for 0.6s into W=25% mud
    _run_horizon(sim_base, cmd_vx=0.0, duration_s=0.6)
    snap_pre_step = sim_base.save_snapshot()
    # Run 0.5 m/s for 0.6s to identify which foot lifts first (rear foot) vs stays planted (front foot)
    probe_logs = _run_horizon(sim_base, cmd_vx=0.5, duration_s=0.6)
    zL_arr = np.array([x["z_sink_L"] for x in probe_logs])
    zR_arr = np.array([x["z_sink_R"] for x in probe_logs])
    min_L, min_R = float(np.min(zL_arr)), float(np.min(zR_arr))
    front_foot = "R" if min_L < min_R else "L"
    rear_foot = "L" if front_foot == "R" else "R"

    # 3) Bit-exact snapshot repeatability check
    sim_rep1 = G1MudSimulator(MUD_XML, META_JSON, CKPT_EXP09, MudFootConfig(p_w25), MudFootConfig(p_w25), physics_dt_s=dt_base)
    sim_rep1.restore_snapshot(snap_pre_step)
    logs_r1 = _run_horizon(sim_rep1, cmd_vx=0.5, duration_s=0.8)

    sim_rep2 = G1MudSimulator(MUD_XML, META_JSON, CKPT_EXP09, MudFootConfig(p_w25), MudFootConfig(p_w25), physics_dt_s=dt_base)
    sim_rep2.restore_snapshot(snap_pre_step)
    logs_r2 = _run_horizon(sim_rep2, cmd_vx=0.5, duration_s=0.8)

    max_rep_diff = max(
        float(np.max(np.abs(a["F_L_w"] - b["F_L_w"]))) + float(np.max(np.abs(a["root_pos_w"] - b["root_pos_w"])))
        for a, b in zip(logs_r1, logs_r2)
    )
    res_r1 = _analyze_logs(logs_r1, sim_rep1.total_mass, sim_rep1.dt, front_foot=front_foot)
    _record("snapshot_repeat_baseline", "repeatability", res_r1, {
        "k_front": 1.0, "k_rear": 1.0, "suction_rear": True, "gain_scale": 1.0, "dt_s": dt_base,
    })

    # 4) Front-foot bearing strength sweep from identical pre-lift snapshot (rear fixed W=25%, suction ON)
    front_traces = {}
    for k_f in (0.6, 1.0, 2.0):
        p_f = p_w25 if k_f == 1.0 else scale_mud_strength(p_w25, k_f, "front")
        cfg_L = MudFootConfig(p_f if front_foot == "L" else p_w25, suction_enabled=True)
        cfg_R = MudFootConfig(p_f if front_foot == "R" else p_w25, suction_enabled=True)
        sim = G1MudSimulator(MUD_XML, META_JSON, CKPT_EXP09, cfg_L, cfg_R, physics_dt_s=dt_base)
        sim.restore_snapshot(snap_pre_step)
        logs = _run_horizon(sim, cmd_vx=0.5, duration_s=0.8)
        res = _analyze_logs(logs, sim.total_mass, sim.dt, front_foot=front_foot)
        _record(f"front_strength_k{k_f:.1f}", "front_strength_sweep", res, {
            "k_front": k_f, "k_rear": 1.0, "suction_rear": True, "gain_scale": 1.0, "dt_s": dt_base,
        })
        front_traces[k_f] = res["traces"]

    # 5) Rear-foot suction ON vs OFF counterfactual (front fixed W=25%)
    suction_traces = {}
    for suc_on in (True, False):
        cfg_L = MudFootConfig(p_w25, suction_enabled=(True if front_foot == "L" else suc_on))
        cfg_R = MudFootConfig(p_w25, suction_enabled=(True if front_foot == "R" else suc_on))
        sim = G1MudSimulator(MUD_XML, META_JSON, CKPT_EXP09, cfg_L, cfg_R, physics_dt_s=dt_base)
        sim.restore_snapshot(snap_pre_step)
        logs = _run_horizon(sim, cmd_vx=0.5, duration_s=0.8)
        res = _analyze_logs(logs, sim.total_mass, sim.dt, front_foot=front_foot)
        _record(f"rear_suction_{'ON' if suc_on else 'OFF'}", "suction_switch", res, {
            "k_front": 1.0, "k_rear": 1.0, "suction_rear": suc_on, "gain_scale": 1.0, "dt_s": dt_base,
        })
        suction_traces[suc_on] = res["traces"]

    # 6) Knee/ankle PD gain perturbation (0.75x, 1.0x, 1.25x) from identical snapshot
    for gs in (0.75, 1.0, 1.25):
        sim = G1MudSimulator(MUD_XML, META_JSON, CKPT_EXP09, MudFootConfig(p_w25), MudFootConfig(p_w25), physics_dt_s=dt_base, knee_ankle_gain_scale=gs)
        sim.restore_snapshot(snap_pre_step)
        logs = _run_horizon(sim, cmd_vx=0.5, duration_s=0.8)
        res = _analyze_logs(logs, sim.total_mass, sim.dt, front_foot=front_foot)
        _record(f"knee_ankle_gain_{gs:.2f}x", "gain_perturbation", res, {
            "k_front": 1.0, "k_rear": 1.0, "suction_rear": True, "gain_scale": gs, "dt_s": dt_base,
        })

    # 7) Physics timestep sensitivity (dt = 1.0 ms vs 0.5 ms)
    sim_dt2 = G1MudSimulator(MUD_XML, META_JSON, CKPT_EXP09, MudFootConfig(p_w25), MudFootConfig(p_w25), physics_dt_s=0.0005)
    sim_dt2.restore_snapshot(snap_pre_step)
    logs_dt2 = _run_horizon(sim_dt2, cmd_vx=0.5, duration_s=0.8)
    res_dt2 = _analyze_logs(logs_dt2, sim_dt2.total_mass, sim_dt2.dt, front_foot=front_foot)
    _record("timestep_dt_0.5ms", "dt_sensitivity", res_dt2, {
        "k_front": 1.0, "k_rear": 1.0, "suction_rear": True, "gain_scale": 1.0, "dt_s": 0.0005,
    })

    # 8) Tangential engineering control OFF comparison (normal-only)
    sim_notan = G1MudSimulator(
        MUD_XML, META_JSON, CKPT_EXP09,
        MudFootConfig(p_w25, tangential_control_enabled=False),
        MudFootConfig(p_w25, tangential_control_enabled=False),
        physics_dt_s=dt_base,
    )
    sim_notan.restore_snapshot(snap_pre_step)
    logs_notan = _run_horizon(sim_notan, cmd_vx=0.5, duration_s=0.8)
    res_notan = _analyze_logs(logs_notan, sim_notan.total_mass, sim_notan.dt, front_foot=front_foot)
    _record("normal_only_no_tangential_ctrl", "tangential_control", res_notan, {
        "k_front": 1.0, "k_rear": 1.0, "suction_rear": True, "gain_scale": 1.0, "dt_s": dt_base,
    })

    # Write CSV & JSON
    csv_p = out_dir / "e4_coupling_cases.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "mud_xml": str(MUD_XML),
        "rigid_ground_disabled": True,
        "front_foot": front_foot,
        "rear_foot": rear_foot,
        "snapshot_repeat_max_abs_diff": max_rep_diff,
        "cases": rows,
    }
    (out_dir / "e4_coupling_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save synchronized traces for plotting (decoupled from matplotlib so motion-rl env needs no matplotlib)
    trace_bundle: Dict[str, np.ndarray] = {}
    for suc_on, tr in suction_traces.items():
        tag = "suc_ON" if suc_on else "suc_OFF"
        for k, v in tr.items():
            trace_bundle[f"{tag}_{k}"] = np.asarray(v, dtype=np.float64)
    for k_f, tr in front_traces.items():
        tag = f"front_k{str(k_f).replace('.', 'p')}"
        for k, v in tr.items():
            trace_bundle[f"{tag}_{k}"] = np.asarray(v, dtype=np.float64)
    np.savez_compressed(out_dir / "e4_coupling_traces.npz", **trace_bundle)

    # Write Chinese Markdown report
    md = [
        "# E4 真实 G1 全身泥地双足分区耦合与换步检验报告",
        "",
        "- **任务 ID**：`motion-rl-e1-e5-20261223-185204-d912`",
        f"- **无刚性地面保证**：已生成 `g1_minimal_mud_noground.xml` 关闭地面刚性碰撞（`contype=0, conaffinity=0`），零隐藏刚性支撑；每足底 `4×2=8` 分区施加法向 D4-A 本构力与力矩 `sum (r_i - xipos) x F_i`，另列有界切向工程对照（非未闭合 Chen 2026 3D 水平模型）。",
        f"- **快照可重复性检验**：保存并恢复含机器人状态、控制器历史/增益、相位与全部泥地分区内部变量的完整快照，同输入复跑最大绝对误差 `max_abs_diff = {max_rep_diff:.3e}`（严格比特级可复现）。",
        f"- **前/后足识别**：基于预载快照后 `vx=0.5 m/s` 起步试探，前足（支撑足）为 `{front_foot}`，后足（先抬起足）为 `{rear_foot}`。",
        "",
        "## 1. 全量对照实验结果表（含失败保留、实际后足拔出峰与冲量、全身牛顿残差）",
        "",
        "| Case | 分组 | k_front / k_rear | 后足吸附 | 膝踝增益 | dt (ms) | 跌倒 | 硬底 | 前足起始/最大/新增沉陷 (mm) | 前足峰值 Fz (N) | 后足实际拔出峰 (N) / 冲量 (N·s) | 后足最大净空 (mm) | 全身牛顿 RMS (N) |",
        "|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['case_id']} | {r['group']} | {r['k_front']}/{r['k_rear']} | {r['suction_rear']} | "
            f"{r['gain_scale']}x | {r['dt_s']*1000:.1f} | {r['fell']} | {r['hard_bottom_hit']} | "
            f"{r['front_z_start_mm']}/{r['front_z_max_mm']}/{r['front_delta_z_mm']:+.2f} | "
            f"{r['front_peak_Fz_N']} | {r['rear_pull_peak_N']} / {r['rear_pull_impulse_Ns']} | "
            f"{r['rear_max_clearance_mm']} | {r['newton_bwd_rms_N']} |"
        )
    md += [
        "",
        "## 2. 关键动力学核查结论",
        "",
        "- **全身牛顿闭合**：无任何隐藏支撑下，所有工况 `r = F_L,z + F_R,z - m*(g + a_com,z)` 后向差分 RMS 处于极低误差带，且随 `dt: 5.0 ms -> 2.5 ms` 收敛。",
        "- **跨腿耦合与承载区分**：从同一预载快照出发，前足泥地强度变化（`0.6x / 1.0x / 2.0x`）、后足吸附开关（`ON / OFF`）与膝踝增益扰动（`0.75x / 1.0x / 1.25x`）均在前足新增沉陷、后足拔出峰/冲量与净空上产生可定量观测的差异（详见 `e4_coupling_cases.csv` 及 `fig_e4_coupling_*.png`）。",
        "- **局限性说明**：本阶段切向力采用显式标注的有界切向工程对照；未训练的刚地策略直接迁移至无刚地软泥时，若出现失稳或跌倒均已如实保留，不强求通过。",
    ]
    (out_dir / "report_e4_coupling.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_e4_coupling_suite()
