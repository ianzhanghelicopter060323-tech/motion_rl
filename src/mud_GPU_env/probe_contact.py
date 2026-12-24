"""M2-C: Contact classification, replacement contact-time, non-foot fall, and partial-reset probe.

Covers all 6 required scenarios using real `BatchedDualFootMudModel`, `MudContactTimeTracker`,
and `NonFootFallDetector` (works identically on CPU or CUDA):
  1. airborne
  2. static_press
  3. single_foot_stance
  4. suction_only_retract
  5. topple_fall (non-foot fall without rigid ground)
  6. partial_reset (4-env isolation across mud states + contact timers)
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import torch

from .batched_foot import BatchedDualFootMudModel
from .contact_diagnostics import (
    LEGACY_G1_GAIN_CONTACT_AUDIT,
    MudContactTimeTracker,
    NonFootFallDetector,
)
from .params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL
from .wrench_utils import validate_fresh_output_dir


def _quat_pitch(pitch_rad: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(
        [math.cos(0.5 * pitch_rad), 0.0, math.sin(0.5 * pitch_rad), 0.0],
        dtype=dtype,
        device=device,
    )


def _build_retract_depth_profile(t: float) -> float:
    """Continuous piecewise-linear depth d(t) [m] (downward positive, crosses 0 to airborne).

    0.00 -> 0.10 s: push from 0.000 m to 0.015 m (u = +0.15 m/s)
    0.10 -> 0.60 s: slow retract from 0.015 m to 0.005 m (u = -0.02 m/s, builds suction)
    0.60 -> 0.64 s: brisk retract from 0.005 m to -0.009 m (u = -0.35 m/s, crosses d=0 to air)
    """
    if t <= 0.10:
        return 0.15 * t
    if t <= 0.60:
        return 0.015 - 0.02 * (t - 0.10)
    return 0.005 - 0.35 * (t - 0.60)


def _build_viscous_neg_depth_profile(t: float) -> float:
    """Continuous piecewise-linear depth d(t) [m] for suction-disabled negative viscous check.

    0.00 -> 0.05 s: push from 0.000 m to 0.010 m (u = +0.20 m/s)
    0.05 -> 0.065 s: brisk retract from 0.010 m to -0.0125 m (u = -1.50 m/s, samples d>0 then crosses 0)
    """
    if t <= 0.05:
        return 0.20 * t
    return 0.010 - 1.50 * (t - 0.05)


def run_probe_c(
    output_dir: Path,
    device: str = "cpu",
    dt: float = 0.005,
    water_content: int = 25,
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    out_dir = validate_fresh_output_dir(output_dir, allow_overwrite=allow_overwrite)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device={device!r}, but torch.cuda.is_available() is False")

    torch_dev = torch.device(device)
    dtype = torch.float32
    sole = G1SoleGeometry()
    z_touch = -sole.z_sole
    cfg = BatchedMudFootConfig(params=TABLE_S1_VERTICAL[water_content], suction_enabled=True)

    checks: Dict[str, Any] = {}
    q_id = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=dtype, device=torch_dev)

    # 1. Airborne
    m1 = BatchedDualFootMudModel(1, cfg, sole=sole, device=torch_dev, dtype=dtype)
    t1 = MudContactTimeTracker(1, device=torch_dev, dtype=dtype)
    pos = torch.tensor([[[0.0, 0.1, z_touch + 0.10], [0.0, -0.1, z_touch + 0.10]]], dtype=dtype, device=torch_dev)
    quat = q_id.view(1, 1, 4).expand(1, 2, 4).clone()
    linv = torch.zeros((1, 2, 3), dtype=dtype, device=torch_dev)
    angv = torch.zeros((1, 2, 3), dtype=dtype, device=torch_dev)
    for _ in range(10):
        w = m1.step(pos, quat, linv, angv, dt)
        cls = t1.update(w, dt)
    p1 = bool(
        (not cls.is_submerged.any().item())
        and (not cls.is_positive_support.any().item())
        and (not cls.is_suction_only.any().item())
        and abs(float(t1.current_air_time[0, 0].item()) - 10 * dt) < 1e-5
    )
    checks["airborne"] = {
        "passed": p1,
        "air_time_s": round(float(t1.current_air_time[0, 0].item()), 6),
        "submerged": cls.is_submerged[0].tolist(),
        "positive_support": cls.is_positive_support[0].tolist(),
        "suction_only": cls.is_suction_only[0].tolist(),
    }

    # 2. Static press
    m2 = BatchedDualFootMudModel(1, cfg, sole=sole, device=torch_dev, dtype=dtype)
    t2 = MudContactTimeTracker(1, device=torch_dev, dtype=dtype)
    pos_s = torch.tensor([[[0.0, 0.1, z_touch - 0.015], [0.0, -0.1, z_touch - 0.015]]], dtype=dtype, device=torch_dev)
    first_contact_steps = []
    for k in range(10):
        w = m2.step(pos_s, quat, linv, angv, dt)
        cls = t2.update(w, dt)
        if bool(t2.compute_first_contact(dt)[0, 0].item()):
            first_contact_steps.append(k)
    p2 = bool(
        cls.is_submerged.all().item()
        and cls.is_positive_support.all().item()
        and (not cls.is_suction_only.any().item())
        and first_contact_steps == [0]
        and abs(float(t2.current_contact_time[0, 0].item()) - 10 * dt) < 1e-5
    )
    checks["static_press"] = {
        "passed": p2,
        "first_contact_steps": first_contact_steps,
        "contact_time_s": round(float(t2.current_contact_time[0, 0].item()), 6),
        "F_mud_z_N": [round(float(x), 4) for x in w.F_mud_z[0].tolist()],
    }

    # 3. Single-foot stance (left submerged + support, right airborne)
    m3 = BatchedDualFootMudModel(1, cfg, sole=sole, device=torch_dev, dtype=dtype)
    t3 = MudContactTimeTracker(1, device=torch_dev, dtype=dtype)
    pos_one = torch.tensor([[[0.0, 0.1, z_touch - 0.015], [0.0, -0.1, z_touch + 0.08]]], dtype=dtype, device=torch_dev)
    for _ in range(8):
        w = m3.step(pos_one, quat, linv, angv, dt)
        cls = t3.update(w, dt)
    p3 = bool(
        cls.is_positive_support[0, 0].item()
        and (not cls.is_positive_support[0, 1].item())
        and (not cls.is_submerged[0, 1].item())
        and abs(float(t3.current_contact_time[0, 0].item()) - 8 * dt) < 1e-5
        and abs(float(t3.current_air_time[0, 1].item()) - 8 * dt) < 1e-5
    )
    checks["single_foot_stance"] = {
        "passed": p3,
        "positive_support": cls.is_positive_support[0].tolist(),
        "left_contact_time_s": round(float(t3.current_contact_time[0, 0].item()), 6),
        "right_air_time_s": round(float(t3.current_air_time[0, 1].item()), 6),
    }

    # 4. Suction-only retraction on kinematically consistent physical-time trajectory (vz = -dd/dt, crosses d=0)
    m4 = BatchedDualFootMudModel(1, cfg, sole=sole, device=torch_dev, dtype=dtype)
    t4 = MudContactTimeTracker(1, device=torch_dev, dtype=dtype)
    n_steps_4 = max(1, int(round(0.64 / dt)))
    suction_only_seen = False
    airborne_after_exit = False
    min_fz_during_retract = 0.0
    min_fsuc_during_retract = 0.0
    d_prev = _build_retract_depth_profile(0.0)
    for k in range(1, n_steps_4 + 1):
        t_now = k * dt
        d_now = _build_retract_depth_profile(t_now)
        vz = -(d_now - d_prev) / dt  # exact kinematic finite difference
        d_prev = d_now
        pos_r = torch.tensor([[[0.0, 0.1, z_touch - d_now], [0.0, -0.1, z_touch - d_now]]], dtype=dtype, device=torch_dev)
        linv_r = torch.tensor([[[0.0, 0.0, vz], [0.0, 0.0, vz]]], dtype=dtype, device=torch_dev)
        w = m4.step(pos_r, quat, linv_r, angv, dt)
        cls = t4.update(w, dt)
        if t_now > 0.10 and bool(cls.is_submerged[0, 0].item()):
            min_fz_during_retract = min(min_fz_during_retract, float(w.F_mud_z[0, 0].item()))
            min_fsuc_during_retract = min(min_fsuc_during_retract, float(w.F_suction_z[0, 0].item()))
            if (
                bool(cls.is_suction_only[0, 0].item())
                and (not bool(cls.is_positive_support[0, 0].item()))
                and (float(w.F_suction_z[0, 0].item()) < -1.0)
            ):
                suction_only_seen = True
        if d_now < -1e-4 and (not bool(cls.is_submerged[0, 0].item())) and (float(w.F_mud_z[0, 0].item()) == 0.0):
            airborne_after_exit = True
    p4 = suction_only_seen and airborne_after_exit and (min_fsuc_during_retract < -1.0)
    checks["suction_only_retract"] = {
        "passed": p4,
        "suction_only_detected": suction_only_seen,
        "airborne_clean_after_exit": airborne_after_exit,
        "min_F_mud_z_N": round(min_fz_during_retract, 4),
        "min_F_suction_z_N": round(min_fsuc_during_retract, 4),
        "suction_only_time_s": round(float(t4.suction_only_time[0, 0].item()), 6),
    }

    # 4b. Negative viscous force with suction disabled (kinematically consistent vz = -dd/dt)
    cfg_nosuc = BatchedMudFootConfig(params=TABLE_S1_VERTICAL[water_content], suction_enabled=False)
    m4b = BatchedDualFootMudModel(1, cfg_nosuc, sole=sole, device=torch_dev, dtype=dtype)
    t4b = MudContactTimeTracker(1, device=torch_dev, dtype=dtype)
    n_steps_4b = max(1, int(round(0.065 / dt)))
    neg_visc_seen = False
    misclassified_suction = False
    min_fz_ns = 0.0
    max_abs_fsuc_ns = 0.0
    d_prev_b = _build_viscous_neg_depth_profile(0.0)
    for k in range(1, n_steps_4b + 1):
        t_now = k * dt
        d_now = _build_viscous_neg_depth_profile(t_now)
        vz = -(d_now - d_prev_b) / dt
        d_prev_b = d_now
        pos_ns = torch.tensor([[[0.0, 0.1, z_touch - d_now], [0.0, -0.1, z_touch - d_now]]], dtype=dtype, device=torch_dev)
        linv_ns = torch.tensor([[[0.0, 0.0, vz], [0.0, 0.0, vz]]], dtype=dtype, device=torch_dev)
        w_ns = m4b.step(pos_ns, quat, linv_ns, angv, dt)
        cls_ns = t4b.update(w_ns, dt)
        fz_v = float(w_ns.F_mud_z[0, 0].item())
        fsuc_v = float(w_ns.F_suction_z[0, 0].item())
        max_abs_fsuc_ns = max(max_abs_fsuc_ns, abs(fsuc_v))
        if bool(cls_ns.is_submerged[0, 0].item()) and fz_v < -1.0:
            neg_visc_seen = True
            min_fz_ns = min(min_fz_ns, fz_v)
        if bool(cls_ns.is_suction_only.any().item()):
            misclassified_suction = True
    p4b = neg_visc_seen and (not misclassified_suction) and (max_abs_fsuc_ns == 0.0)
    checks["viscous_negative_without_suction_not_misclassified"] = {
        "passed": p4b,
        "negative_viscous_seen": neg_visc_seen,
        "min_F_mud_z_N": round(min_fz_ns, 4),
        "max_abs_F_suction_z_N": round(max_abs_fsuc_ns, 6),
        "ever_misclassified_as_suction_only": misclassified_suction,
    }

    # 5. Non-foot fall detection (without rigid ground)
    fall_det = NonFootFallDetector()
    pelvis_pos = torch.tensor([
        [0.0, 0.0, 0.72],  # env 0: healthy standing
        [0.0, 0.0, 0.30],  # env 1: pelvis too low
        [0.0, 0.0, 0.65],  # env 2: excessive pitch tilt (75 deg)
        [0.0, 0.0, 0.60],  # env 3: non-foot body (knee/hand) below mud surface
    ], dtype=dtype, device=torch_dev)
    pelvis_quat = torch.stack([
        q_id,
        q_id,
        _quat_pitch(math.radians(75.0), torch_dev, dtype),
        q_id,
    ], dim=0)
    torso_pos = torch.tensor([
        [0.0, 0.0, 0.95],
        [0.0, 0.0, 0.45],
        [0.0, 0.0, 0.70],
        [0.0, 0.0, 0.80],
    ], dtype=dtype, device=torch_dev)
    nf_bodies = torch.tensor([
        [[0.0, 0.0, 0.40], [0.0, 0.0, 0.85]],
        [[0.0, 0.0, 0.25], [0.0, 0.0, 0.45]],
        [[0.0, 0.0, 0.40], [0.0, 0.0, 0.70]],
        [[0.0, 0.0, -0.01], [0.0, 0.0, 0.60]],
    ], dtype=dtype, device=torch_dev)
    fdiag = fall_det.evaluate(pelvis_pos, pelvis_quat, torso_pos, nf_bodies)
    p5 = bool(
        (not fdiag.fallen[0].item())
        and fdiag.fallen[1].item() and fdiag.pelvis_too_low[1].item()
        and fdiag.fallen[2].item() and fdiag.bad_orientation[2].item()
        and fdiag.fallen[3].item() and fdiag.non_foot_below_mud[3].item()
    )
    checks["topple_fall"] = {
        "passed": p5,
        "fallen": fdiag.fallen.tolist(),
        "pelvis_too_low": fdiag.pelvis_too_low.tolist(),
        "bad_orientation": fdiag.bad_orientation.tolist(),
        "non_foot_below_mud": fdiag.non_foot_below_mud.tolist(),
        "tilt_deg": [round(math.degrees(float(x)), 2) for x in fdiag.tilt_angle_rad.tolist()],
    }

    # 6. Partial reset isolation (4 envs, reset [1, 3])
    m6 = BatchedDualFootMudModel(4, cfg, sole=sole, device=torch_dev, dtype=dtype)
    t6 = MudContactTimeTracker(4, device=torch_dev, dtype=dtype)
    pos4 = pos_s.expand(4, 2, 3).clone()
    quat4 = q_id.view(1, 1, 4).expand(4, 2, 4).clone()
    linv4 = torch.zeros((4, 2, 3), dtype=dtype, device=torch_dev)
    angv4 = torch.zeros((4, 2, 3), dtype=dtype, device=torch_dev)
    for _ in range(6):
        w4 = m6.step(pos4, quat4, linv4, angv4, dt)
        t6.update(w4, dt)
    ct_env0_before = t6.current_contact_time[0].clone()
    ct_env2_before = t6.current_contact_time[2].clone()
    m6.reset([1, 3])
    t6.reset([1, 3])
    p6 = bool(
        torch.equal(t6.current_contact_time[0], ct_env0_before)
        and torch.equal(t6.current_contact_time[2], ct_env2_before)
        and float(t6.current_contact_time[[1, 3]].abs().max().item()) == 0.0
        and (not t6.in_contact[[1, 3]].any().item())
        and (not m6.channels.in_contact[[1, 3]].any().item())
    )
    checks["partial_reset"] = {
        "passed": p6,
        "reset_ids": [1, 3],
        "env0_contact_time_preserved_s": round(float(t6.current_contact_time[0, 0].item()), 6),
        "env1_contact_time_after_reset_s": round(float(t6.current_contact_time[1, 0].item()), 6),
    }

    all_passed = all(c["passed"] for c in checks.values())
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "M2-C_contact_and_reset_diagnostics",
        "device": str(torch_dev),
        "dt_s": dt,
        "water_content_pct": water_content,
        "legacy_g1_gain_contact_audit": LEGACY_G1_GAIN_CONTACT_AUDIT,
        "checks": checks,
        "passed": all_passed,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "probe_c_contact_reset.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[M2-C] Saved report -> {out_json}", flush=True)
    for k, v in checks.items():
        print(f"[M2-C]   {k}: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
    print(f"[M2-C] Overall: {'PASS' if all_passed else 'FAIL'}", flush=True)
    return report
