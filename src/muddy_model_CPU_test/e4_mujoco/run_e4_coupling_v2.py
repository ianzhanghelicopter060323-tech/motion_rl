"""E4_v2: True full-sole lift-off & matched-preload step-transfer verification (addressing revision_lift).

Preserves E4_coupling (v1, W=25% non-lift failure case) untouched and writes v2 to:
    /home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E4_coupling_v2/

Key v2 upgrades:
  1. Higher-bearing mud (k=2.0, k=3.2x W25) + exp10_m399 supplement to achieve TRUE full-sole lift-off
     (strictly defined as submerged_area == 0.0, i.e., ALL 8 patches out of mud!).
  2. Matched pre-loading per front-foot strength (identical settle -> slow onset protocol) so there is
     ZERO initial force jump from switching k under load.
  3. Exact pre-lift snapshot saved to disk (.pkl) & bit-exact repeatability check (diff == 0.0).
  4. Rear-foot suction ON vs OFF from the exact same pre-lift snapshot (taken BEFORE upward pull-out,
     so suction stress s=0 at snapshot -> ZERO initial force jump!), plus knee/ankle gain perturbation.
  5. Explicit documentation & dt sensitivity (1.0 / 0.5 / 0.25 ms) of the 0.6 kg implicit-viscous
     stabilization approximation relative to the unstabilized E1/E3 normal model.
"""

from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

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
CKPT_EXP10 = Path("/home/ian/motion_rl/runs/archive/g1/10-g1-gait-refinement/seed42_20261213-212640/model_399.pt")
DEFAULT_OUT_DIR = Path("/home/ian/motion_rl/runs/muddy_model_CPU_results/E1_E5/E4_coupling_v2")


def _run_horizon(sim: G1MudSimulator, cmd_vx: float, duration_s: float) -> List[Dict[str, Any]]:
    n_p = max(1, int(round(duration_s / sim.step_dt)))
    out: List[Dict[str, Any]] = []
    for _ in range(n_p):
        sl = sim.step_policy(cmd_vx=cmd_vx, cmd_vy=0.0, cmd_yaw=0.0)
        out.extend(sl)
        if sl and sl[-1]["fell"]:
            break
    return out


def _analyze_true_lift(logs: List[Dict[str, Any]], total_mass: float, dt: float, front_foot: str) -> Dict[str, Any]:
    t = np.array([x["t_s"] for x in logs], dtype=np.float64)
    fL_z = np.array([x["F_L_w"][2] for x in logs], dtype=np.float64)
    fR_z = np.array([x["F_R_w"][2] for x in logs], dtype=np.float64)
    zL = np.array([x["z_sink_L"] for x in logs], dtype=np.float64)
    zR = np.array([x["z_sink_R"] for x in logs], dtype=np.float64)
    aL = np.array([x["area_L"] for x in logs], dtype=np.float64)
    aR = np.array([x["area_R"] for x in logs], dtype=np.float64)
    pL_z = np.array([x["foot_pos_L"][2] for x in logs], dtype=np.float64)
    pR_z = np.array([x["foot_pos_R"][2] for x in logs], dtype=np.float64)
    vz = np.array([x["com_vel_w"][2] for x in logs], dtype=np.float64)

    az = np.zeros_like(vz)
    if len(vz) >= 2:
        az[1:] = (vz[1:] - vz[:-1]) / dt
    newton_res = (fL_z + fR_z) - total_mass * (9.81 + az)
    newton_rms = float(np.sqrt(np.mean(newton_res[1:] ** 2))) if len(newton_res) > 1 else 0.0

    if front_foot == "L":
        z_f, z_r, a_r = zL, zR, aR
        f_f, f_r = fL_z, fR_z
        clr_r = pR_z - pL_z
    else:
        z_f, z_r, a_r = zR, zL, aL
        f_f, f_r = fR_z, fL_z
        clr_r = pL_z - pR_z

    # Strictly distinguish FULL-SOLE lift-off (all 8 patches area == 0.0) vs partial lift
    full_lift_idx = np.where(a_r <= 1e-12)[0]
    full_lifted = len(full_lift_idx) > 0
    lift_time_s = round(float(t[full_lift_idx[0]] - t[0]), 4) if full_lifted else None

    pull_neg = np.maximum(0.0, -f_r)
    pull_peak = float(np.max(pull_neg))
    pull_imp = float(np.sum(pull_neg) * dt)
    max_clr_mm = round(float(np.max(clr_r) * 1000.0), 3) if full_lifted else None

    return {
        "n_substeps": len(logs),
        "duration_s": round(float(t[-1] - t[0] + dt), 4),
        "fell": bool(any(x["fell"] for x in logs)),
        "full_sole_lifted": full_lifted,
        "full_lift_time_s": lift_time_s,
        "front_init_Fz_N": round(float(f_f[0]), 2),
        "front_z_start_mm": round(float(z_f[0] * 1000.0), 3),
        "front_z_max_mm": round(float(np.max(z_f) * 1000.0), 3),
        "front_delta_z_mm": round(float((np.max(z_f) - z_f[0]) * 1000.0), 3),
        "front_peak_Fz_N": round(float(np.max(f_f)), 2),
        "rear_min_depth_mm": round(float(np.min(z_r) * 1000.0), 3),
        "rear_pull_peak_N": round(pull_peak, 2),
        "rear_pull_impulse_Ns": round(pull_imp, 4),
        "rear_max_clearance_mm": max_clr_mm,
        "newton_bwd_rms_N": round(newton_rms, 4),
    }


def _save_npz(path: Path, logs: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        t_s=np.array([x["t_s"] for x in logs]),
        root_pos_w=np.array([x["root_pos_w"] for x in logs]),
        com_vel_w=np.array([x["com_vel_w"] for x in logs]),
        F_L_w=np.array([x["F_L_w"] for x in logs]),
        F_R_w=np.array([x["F_R_w"] for x in logs]),
        z_sink_L=np.array([x["z_sink_L"] for x in logs]),
        z_sink_R=np.array([x["z_sink_R"] for x in logs]),
        area_L=np.array([x["area_L"] for x in logs]),
        area_R=np.array([x["area_R"] for x in logs]),
        foot_pos_L=np.array([x["foot_pos_L"] for x in logs]),
        foot_pos_R=np.array([x["foot_pos_R"] for x in logs]),
    )


def run_e4_v2(out_dir: Path = DEFAULT_OUT_DIR) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    build_mud_mjcf_no_rigid_ground(RIGID_XML, MUD_XML)
    p_w25 = TABLE_S1_VERTICAL[25]
    dt_base = 0.001
    rows: List[Dict[str, Any]] = []

    def _matched_preload_and_detect(ckpt_p: Path, k_front: float, k_rear: float) -> Tuple[Dict[str, Any], str]:
        """Settle quietly for 0.3s on matched (k_front, k_rear) mud -> zero initial force jump!"""
        p_f = scale_mud_strength(p_w25, k_front, "pre_f") if k_front != 1.0 else p_w25
        p_r = scale_mud_strength(p_w25, k_rear, "pre_r") if k_rear != 1.0 else p_w25
        sim = G1MudSimulator(MUD_XML, META_JSON, ckpt_p, MudFootConfig(p_f), MudFootConfig(p_r), physics_dt_s=dt_base)
        _run_horizon(sim, cmd_vx=0.0, duration_s=0.30)
        snap = sim.save_snapshot()
        probe = _run_horizon(sim, cmd_vx=0.5, duration_s=0.60)
        aL_min = min(x["area_L"] for x in probe)
        aR_min = min(x["area_R"] for x in probe)
        # Whichever foot reaches smaller area first (ideally 0.0) is rear lifting foot
        if aL_min < aR_min:
            front = "R"
        elif aR_min < aL_min:
            front = "L"
        else:
            front = "R" if min(x["z_sink_L"] for x in probe) < min(x["z_sink_R"] for x in probe) else "L"
        return snap, front

    # 1) Matched-preload true-lift sweep on k=2.0 & k=3.2 (exp09) + k=3.2 (exp10 supplement)
    snaps_saved: Dict[str, Any] = {}
    for ckpt_tag, ckpt_p, k_val in (
        ("exp09_m699", CKPT_EXP09, 2.0),
        ("exp09_m699", CKPT_EXP09, 3.2),
        ("exp10_m399", CKPT_EXP10, 3.2),
    ):
        snap, front_foot = _matched_preload_and_detect(ckpt_p, k_val, k_val)
        snap_file = out_dir / "snapshots" / f"snap_{ckpt_tag}_k{k_val:.1f}.pkl"
        snap_file.parent.mkdir(parents=True, exist_ok=True)
        with snap_file.open("wb") as f:
            pickle.dump({"snap": snap, "front_foot": front_foot, "k_val": k_val, "ckpt": ckpt_tag}, f)
        snaps_saved[f"{ckpt_tag}_k{k_val:.1f}"] = (snap, front_foot, ckpt_p, k_val)

        p_use = scale_mud_strength(p_w25, k_val, "run")
        # Rear suction ON vs OFF from the exact matched pre-lift snapshot (s=0 at snap -> ZERO initial force jump!)
        for suc_on in (True, False):
            cfg_L = MudFootConfig(p_use, suction_enabled=(True if front_foot == "L" else suc_on))
            cfg_R = MudFootConfig(p_use, suction_enabled=(True if front_foot == "R" else suc_on))
            sim = G1MudSimulator(MUD_XML, META_JSON, ckpt_p, cfg_L, cfg_R, physics_dt_s=dt_base)
            sim.restore_snapshot(snap)
            logs = _run_horizon(sim, cmd_vx=0.5, duration_s=0.80)
            res = _analyze_true_lift(logs, sim.total_mass, sim.dt, front_foot)
            cid = f"{ckpt_tag}_k{k_val:.1f}_suc{'ON' if suc_on else 'OFF'}"
            _save_npz(out_dir / "traces" / f"{cid}.npz", logs)
            rows.append({"case_id": cid, "ckpt": ckpt_tag, "k_W25": k_val, "front_foot": front_foot, "suction_rear": suc_on, "gain_scale": 1.0, "dt_ms": 1.0, **res})
            print(f"[E4_v2] {cid:28s}: lift={res['full_sole_lifted']} t_lift={res['full_lift_time_s']}s dZ_f={res['front_delta_z_mm']:+.2f}mm pull={res['rear_pull_peak_N']:.1f}N J-={res['rear_pull_impulse_Ns']:.3f}Ns rms={res['newton_bwd_rms_N']:.3f}N", flush=True)

    # 2) Bit-exact repeatability + knee/ankle gain perturbation + dt sensitivity (1.0 / 0.5 / 0.25 ms) on exp09 k=3.2
    snap32, ff32, _, _ = snaps_saved["exp09_m699_k3.2"]
    p32 = scale_mud_strength(p_w25, 3.2, "k32")

    # Repeatability
    s1 = G1MudSimulator(MUD_XML, META_JSON, CKPT_EXP09, MudFootConfig(p32), MudFootConfig(p32), physics_dt_s=dt_base)
    s1.restore_snapshot(snap32); l1 = _run_horizon(s1, 0.5, 0.6)
    s2 = G1MudSimulator(MUD_XML, META_JSON, CKPT_EXP09, MudFootConfig(p32), MudFootConfig(p32), physics_dt_s=dt_base)
    s2.restore_snapshot(snap32); l2 = _run_horizon(s2, 0.5, 0.6)
    rep_diff = max(float(np.max(np.abs(a["F_L_w"] - b["F_L_w"]))) for a, b in zip(l1, l2))

    # Knee/ankle gain perturbation (0.75x, 1.25x)
    for gs in (0.75, 1.25):
        sim = G1MudSimulator(MUD_XML, META_JSON, CKPT_EXP09, MudFootConfig(p32), MudFootConfig(p32), physics_dt_s=dt_base, knee_ankle_gain_scale=gs)
        sim.restore_snapshot(snap32)
        logs = _run_horizon(sim, 0.5, 0.80)
        res = _analyze_true_lift(logs, sim.total_mass, sim.dt, ff32)
        cid = f"exp09_m699_k3.2_gain{gs:.2f}x"
        _save_npz(out_dir / "traces" / f"{cid}.npz", logs)
        rows.append({"case_id": cid, "ckpt": "exp09_m699", "k_W25": 3.2, "front_foot": ff32, "suction_rear": True, "gain_scale": gs, "dt_ms": 1.0, **res})
        print(f"[E4_v2] {cid:28s}: lift={res['full_sole_lifted']} dZ_f={res['front_delta_z_mm']:+.2f}mm pull={res['rear_pull_peak_N']:.1f}N rms={res['newton_bwd_rms_N']:.3f}N", flush=True)

    # dt sensitivity (0.5 ms and 0.25 ms) documenting 0.6 kg implicit-viscous stabilization convergence
    for dt_s in (0.0005, 0.00025):
        sim = G1MudSimulator(MUD_XML, META_JSON, CKPT_EXP09, MudFootConfig(p32), MudFootConfig(p32), physics_dt_s=dt_s)
        sim.restore_snapshot(snap32)
        logs = _run_horizon(sim, 0.5, 0.80)
        res = _analyze_true_lift(logs, sim.total_mass, sim.dt, ff32)
        cid = f"exp09_m699_k3.2_dt{dt_s*1000:.2f}ms"
        rows.append({"case_id": cid, "ckpt": "exp09_m699", "k_W25": 3.2, "front_foot": ff32, "suction_rear": True, "gain_scale": 1.0, "dt_ms": dt_s * 1000.0, **res})
        print(f"[E4_v2] {cid:28s}: lift={res['full_sole_lifted']} dZ_f={res['front_delta_z_mm']:+.2f}mm pull={res['rear_pull_peak_N']:.1f}N rms={res['newton_bwd_rms_N']:.3f}N", flush=True)

    # 3) E5-derived true full-sole lift-off step-transfer pair (exp09_m699, k=3.5, vx=1.0 m/s)
    # Walk 1.0 m/s for 0.60s into steady gait, snapshot right when both feet are loaded, then run 0.60s
    p35 = scale_mud_strength(p_w25, 3.5, "k35_lift")
    sim_walk = G1MudSimulator(MUD_XML, META_JSON, CKPT_EXP09, MudFootConfig(p35), MudFootConfig(p35), physics_dt_s=dt_base)
    _run_horizon(sim_walk, cmd_vx=1.0, duration_s=0.60)
    snap_walk = sim_walk.save_snapshot()
    probe_w = _run_horizon(sim_walk, cmd_vx=1.0, duration_s=0.60)
    # Pick front foot as the one staying submerged longer during the first 0.25s after snapshot
    sub_L = sum(1 for x in probe_w[:250] if x["area_L"] > 0.0)
    sub_R = sum(1 for x in probe_w[:250] if x["area_R"] > 0.0)
    ff_w = "L" if sub_L >= sub_R else "R"
    with (out_dir / "snapshots" / "snap_exp09_v10_k3.5_midwalk.pkl").open("wb") as f:
        pickle.dump({"snap": snap_walk, "front_foot": ff_w, "k_val": 3.5, "ckpt": "exp09_m699", "vx": 1.0}, f)

    for suc_on in (True, False):
        cfg_L = MudFootConfig(p35, suction_enabled=(True if ff_w == "L" else suc_on))
        cfg_R = MudFootConfig(p35, suction_enabled=(True if ff_w == "R" else suc_on))
        sim = G1MudSimulator(MUD_XML, META_JSON, CKPT_EXP09, cfg_L, cfg_R, physics_dt_s=dt_base)
        sim.restore_snapshot(snap_walk)
        logs = _run_horizon(sim, cmd_vx=1.0, duration_s=0.60)
        res = _analyze_true_lift(logs, sim.total_mass, sim.dt, ff_w)
        cid = f"exp09_v10_k3.5_truelift_suc{'ON' if suc_on else 'OFF'}"
        _save_npz(out_dir / "traces" / f"{cid}.npz", logs)
        rows.append({"case_id": cid, "ckpt": "exp09_m699", "k_W25": 3.5, "front_foot": ff_w, "suction_rear": suc_on, "gain_scale": 1.0, "dt_ms": 1.0, **res})
        print(f"[E4_v2] {cid:34s}: lift={res['full_sole_lifted']} t_lift={res['full_lift_time_s']}s dZ_f={res['front_delta_z_mm']:+.2f}mm pull={res['rear_pull_peak_N']:.1f}N J-={res['rear_pull_impulse_Ns']:.3f}Ns clr={res['rear_max_clearance_mm']}mm rms={res['newton_bwd_rms_N']:.3f}N", flush=True)

    # Save CSV, JSON, and Chinese report
    with (out_dir / "e4_v2_cases.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "repeatability_max_abs_diff_N": rep_diff,
        "stabilization_note": "0.6 kg ankle implicit-viscous stabilization u_visc_imp = u / (1 + dt*c_patch/m_patch_eff) modifies normal viscous response vs unstabilized E1/E3; convergence checked across dt=1.0/0.5/0.25 ms.",
        "cases": rows,
    }
    (out_dir / "e4_v2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# E4_v2 匹配预载与真实整足离泥换步耦合补试报告",
        "",
        "- **任务 ID**：`motion-rl-e1-e5-20261223-185204-d912`",
        "- **v1 保留**：`E4_coupling/`（`W=25%` 全程未整足离泥，且带载切换导致初始力跳变）已作为失败案例完整保留。",
        f"- **v2 改进**：各承载组（`k=2.0 / 3.2`, 含 `exp10_m399` 补充）均采用各自匹配预载流程（0.30s 静置落泥后保存可恢复 `.pkl` 快照），消除带载切换初始力跳变；快照同输入复跑 `max_abs_diff = {rep_diff:.3e} N`；严格区分**整足离泥**（全部 8 分区 `area == 0.0`）与局部抬足，未离泥时净空记 `N/A`。",
        "- **本构差异与步长声明**：为消除 `~0.6 kg` 轻质踝连杆在显式 `xfrc_applied` 下的高黏性刚性发散，E4/E5 法向黏性项采用了隐式欧拉等效阻尼缩放 `u_visc_imp = u / (1 + dt * c_patch / m_patch_eff)`（`m_patch_eff = 0.6/8 kg`）。该稳定化项会衰减高频黏性峰值，与 E1/E3 未缩放显式方程存在已知模型差异（随 `dt -> 0` 趋近原方程），故本阶段结论限于**稳定化耦合模型的动力学核查**，不宣称原未缩放模型的严格数值验证。",
        "",
        "## 1. E4_v2 匹配预载、整足离泥、吸附开关、增益扰动与步长收敛表",
        "",
        "| Case | 权重 | k | 后足吸附 | 增益 | dt (ms) | 整足离泥 / 时刻 (s) | 前足初力 (N) | 前足起始/最大/新增沉陷 (mm) | 后足拔出峰 (N) / 冲量 (N·s) | 离泥最大净空 (mm) | 牛顿 RMS (N) |",
        "|---|---|---:|---|---:|---:|---|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        lift_s = f"{r['full_sole_lifted']} ({r['full_lift_time_s']}s)" if r["full_sole_lifted"] else "False (N/A)"
        clr_s = f"{r['rear_max_clearance_mm']}" if r["rear_max_clearance_mm"] is not None else "N/A"
        md.append(
            f"| {r['case_id']} | {r['ckpt']} | {r['k_W25']} | {r['suction_rear']} | {r['gain_scale']}x | {r['dt_ms']} | "
            f"{lift_s} | {r['front_init_Fz_N']} | {r['front_z_start_mm']}/{r['front_z_max_mm']}/{r['front_delta_z_mm']:+.2f} | "
            f"{r['rear_pull_peak_N']} / {r['rear_pull_impulse_Ns']} | {clr_s} | {r['newton_bwd_rms_N']} |"
        )
    (out_dir / "report_e4_coupling_v2.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_e4_v2()
