"""M1 CPU/GPU parity benchmark and error report generator against frozen Mud Model V1.0.

Compares:
  - Line A: BatchedScalarMudChannel vs frozen `src/muddy_model_CPU_test/core.py::ScalarMudChannel` (exact D4-A)
  - Line B: BatchedDualFootMudModel vs frozen `src/muddy_model_CPU_test/e4_mujoco/mud_coupling.py::ZonedMudFoot` (E4 4x2)

Supports specifying `--device cpu|cuda` and `--dtype float64|float32`, with tolerances
fixed a priori by physical dimension and precision.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
CPU_MUD_DIR = REPO_ROOT / "src" / "muddy_model_CPU_test"

from .batched_d4a import BatchedScalarMudChannel
from .batched_foot import BatchedDualFootMudModel, quat_wxyz_to_rotmat
from .params import (
    BatchedMudFootConfig,
    G1SoleGeometry,
    TABLE_S1_VERTICAL,
    UnresolvedAssumptions,
)

# Fixed a priori tolerances by dtype and physical quantity
PARITY_TOLERANCES: Dict[str, Dict[str, Dict[str, float]]] = {
    "float64": {
        "stress_Pa": {"atol": 1e-9, "rtol": 1e-11},
        "dimensionless": {"atol": 1e-12, "rtol": 1e-12},
        "force_N": {"atol": 1e-9, "rtol": 1e-11},
        "torque_Nm": {"atol": 1e-10, "rtol": 1e-11},
        "impulse_Ns": {"atol": 1e-10, "rtol": 1e-11},
        "depth_m": {"atol": 1e-12, "rtol": 1e-12},
        "area_m2": {"atol": 1e-12, "rtol": 1e-12},
    },
    "float32": {
        "stress_Pa": {"atol": 1.0e-1, "rtol": 5.0e-4},
        "dimensionless": {"atol": 5.0e-5, "rtol": 5.0e-5},
        "force_N": {"atol": 5.0e-3, "rtol": 5.0e-4},
        "torque_Nm": {"atol": 5.0e-4, "rtol": 5.0e-4},
        "impulse_Ns": {"atol": 5.0e-4, "rtol": 5.0e-4},
        "depth_m": {"atol": 1.0e-6, "rtol": 1.0e-5},
        "area_m2": {"atol": 1.0e-7, "rtol": 1.0e-5},
    },
}


def _load_frozen_cpu_classes() -> Tuple[Any, Any, Any, Any, Any, Any]:
    """Import frozen CPU reference classes without modifying frozen files or requiring mujoco."""
    for p in (str(CPU_MUD_DIR), str(CPU_MUD_DIR / "e3b_bearing"), str(CPU_MUD_DIR / "e4_mujoco")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import core as frozen_core  # type: ignore
    import params as frozen_params  # type: ignore
    from load_extractor import G1SoleGeometry as FrozenG1SoleGeometry  # type: ignore

    injected_stub = False
    if "mujoco" not in sys.modules:
        try:
            import mujoco  # type: ignore  # noqa: F401
        except ImportError:
            sys.modules["mujoco"] = types.ModuleType("mujoco")
            injected_stub = True
    try:
        import mud_coupling as frozen_e4  # type: ignore
    finally:
        if injected_stub and "mujoco" in sys.modules:
            del sys.modules["mujoco"]

    return (
        frozen_core,
        frozen_params,
        FrozenG1SoleGeometry,
        frozen_e4.MudFootConfig,
        frozen_e4.ZonedMudFoot,
        injected_stub,
    )


def _metric_stats(cand: np.ndarray, ref: np.ndarray, dt: float, tol: Dict[str, float]) -> Dict[str, Any]:
    diff = np.abs(cand - ref)
    max_abs = float(np.max(diff))
    worst_idx = int(np.argmax(diff.reshape(diff.shape[0], -1).max(axis=1))) if diff.ndim > 1 else int(np.argmax(diff))
    ref_scale = np.maximum(np.abs(ref), 1e-12)
    rel = np.where(np.abs(ref) > tol["atol"], diff / ref_scale, 0.0)
    max_rel = float(np.max(rel))
    within = bool(np.all(diff <= tol["atol"] + tol["rtol"] * np.abs(ref)))
    return {
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "worst_step": worst_idx,
        "worst_time_s": round((worst_idx + 1) * dt, 6),
        "atol": tol["atol"],
        "rtol": tol["rtol"],
        "passed": within,
    }


def _build_line_a_trajectory(dt: float = 0.005) -> Tuple[np.ndarray, np.ndarray]:
    """Build 1D depth/velocity sequence covering air->mud entry, push, hold, re-push,
    retract (suction), mud->air exit, airborne hover, and second touchdown.
    """
    segments = [
        # (num_steps, u_down_mps) starting from d = -0.006 m (airborne)
        (4, 0.40),    # crosses d=0 on step 2 (air -> mud split)
        (18, 0.25),   # push deeper to ~0.024 m
        (10, 0.00),   # hold (thixotropic rebuild)
        (10, 0.18),   # re-push
        (24, -0.22),  # retract (triggers reversal & suction) -> crosses d=0 (mud -> air split)
        (8, 0.00),    # airborne hover (d < 0)
        (16, 0.30),   # second touchdown (air -> mud split, clean reset check)
        (10, -0.15),  # second retraction
    ]
    d_list = [-0.006]
    u_list = [segments[0][1]]
    d_cur = -0.006
    for n_steps, u_val in segments:
        for _ in range(n_steps):
            d_cur = d_cur + u_val * dt
            d_list.append(d_cur)
            u_list.append(u_val)
    return np.asarray(d_list, dtype=np.float64), np.asarray(u_list, dtype=np.float64)


def run_line_a_parity(
    device: torch.device,
    dtype: torch.dtype,
    water_contents: Sequence[int] = (25, 35, 45),
    dt: float = 0.005,
) -> Dict[str, Any]:
    frozen_core, frozen_params, _, _, _, _ = _load_frozen_cpu_classes()
    tol_key = "float64" if dtype == torch.float64 else "float32"
    tols = PARITY_TOLERANCES[tol_key]

    d_seq, u_seq = _build_line_a_trajectory(dt=dt)
    n_steps = len(d_seq) - 1
    foot_area = frozen_params.FootGeometry().area

    per_wc: Dict[str, Any] = {}
    all_passed = True

    for wc in water_contents:
        ref_p = frozen_params.TABLE_S1_VERTICAL[wc]
        ref_a = frozen_params.UnresolvedAssumptions()
        ref_ch = frozen_core.ScalarMudChannel(ref_p, ref_a, sigma_Y_mode="table")

        gpu_ch = BatchedScalarMudChannel(
            batch_shape=(1,),
            params=TABLE_S1_VERTICAL[wc],
            assumptions=UnresolvedAssumptions(),
            sigma_Y_mode="table",
            device=device,
            dtype=dtype,
        )

        ref_hist: Dict[str, List[float]] = {
            k: [] for k in ("sigma_b", "sigma_th", "sigma_s_raw", "sigma_s_gated", "sigma_tot", "xi", "q", "s", "gamma0", "Fz")
        }
        cand_hist: Dict[str, List[float]] = {k: [] for k in ref_hist}
        event_mismatches = {"in_contact": 0, "suction_active": 0, "released": 0, "reversal": 0}

        for k in range(n_steps):
            d0, u0 = float(d_seq[k]), float(u_seq[k])
            d1, u1 = float(d_seq[k + 1]), float(u_seq[k + 1])

            prev_ref_phase = ref_ch.state.last_phase
            prev_ref_contact = ref_ch.state.in_contact
            r_out, r_left = ref_ch.step(d0, u0, d1, u1, dt, release_on_zero=True)
            r_released = r_left is not None
            r_reversal = (not r_released) and r_out.in_contact and (ref_ch.state.last_phase == "retract") and (
                (not prev_ref_contact) or (prev_ref_phase != "retract")
            )

            g_out = gpu_ch.step(
                torch.tensor([d0], device=device, dtype=dtype),
                torch.tensor([u0], device=device, dtype=dtype),
                torch.tensor([d1], device=device, dtype=dtype),
                torch.tensor([u1], device=device, dtype=dtype),
                dt,
                release_on_zero=True,
            )

            for field in ("sigma_b", "sigma_th", "sigma_s_raw", "sigma_s_gated", "sigma_tot", "xi", "q", "s", "gamma0"):
                ref_hist[field].append(float(getattr(r_out, field)))
                cand_hist[field].append(float(getattr(g_out, field)[0].detach().cpu().item()))
            ref_hist["Fz"].append(foot_area * float(r_out.sigma_tot))
            cand_hist["Fz"].append(foot_area * float(g_out.sigma_tot[0].detach().cpu().item()))

            if bool(g_out.in_contact[0].item()) != bool(r_out.in_contact):
                event_mismatches["in_contact"] += 1
            if bool(g_out.suction_active[0].item()) != bool(r_out.suction_active):
                event_mismatches["suction_active"] += 1
            if bool(g_out.released[0].item()) != bool(r_released):
                event_mismatches["released"] += 1
            if bool(g_out.reversal_triggered[0].item()) != bool(r_reversal):
                event_mismatches["reversal"] += 1

        field_map = {
            "sigma_b": "stress_Pa",
            "sigma_th": "stress_Pa",
            "sigma_s_raw": "stress_Pa",
            "sigma_s_gated": "stress_Pa",
            "sigma_tot": "stress_Pa",
            "q": "stress_Pa",
            "s": "stress_Pa",
            "xi": "dimensionless",
            "gamma0": "dimensionless",
            "Fz": "force_N",
        }
        metrics: Dict[str, Any] = {}
        wc_pass = all(v == 0 for v in event_mismatches.values())
        for f, dim_key in field_map.items():
            m = _metric_stats(np.asarray(cand_hist[f]), np.asarray(ref_hist[f]), dt, tols[dim_key])
            metrics[f] = m
            wc_pass = wc_pass and m["passed"]

        imp_ref = float(np.sum(ref_hist["Fz"]) * dt)
        imp_cand = float(np.sum(cand_hist["Fz"]) * dt)
        imp_abs = abs(imp_cand - imp_ref)
        imp_rel = imp_abs / max(abs(imp_ref), 1e-12)
        imp_tol = tols["impulse_Ns"]
        imp_pass = imp_abs <= imp_tol["atol"] + imp_tol["rtol"] * abs(imp_ref)
        wc_pass = wc_pass and imp_pass
        all_passed = all_passed and wc_pass

        per_wc[f"W{wc}"] = {
            "passed": wc_pass,
            "num_steps": n_steps,
            "dt_s": dt,
            "metrics": metrics,
            "impulse_Fz_Ns": {
                "ref": imp_ref,
                "cand": imp_cand,
                "abs_err": imp_abs,
                "rel_err": imp_rel,
                "passed": imp_pass,
            },
            "event_mismatches": event_mismatches,
        }

    return {"line": "A_exact_vertical_D4A", "passed": all_passed, "cases": per_wc}


def _euler_xyz_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.array([w, x, y, z], dtype=np.float64)


def _quat_np_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _make_foot_scenario(name: str, dt: float = 0.005) -> Dict[str, np.ndarray]:
    """Generate deterministic dual-foot pose/vel trajectories (T, 2, ...)."""
    sole_z = G1SoleGeometry().z_sole  # -0.034424
    # At ankle_z = -sole_z = +0.034424, flat sole touches z=0
    z_touch = -sole_z

    if name == "vertical_cycle":
        d_seq, u_seq = _build_line_a_trajectory(dt=dt)
        T = len(d_seq) - 1
        pos = np.zeros((T, 2, 3), dtype=np.float64)
        com = np.zeros((T, 2, 3), dtype=np.float64)
        quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T, 2, 1))
        linv = np.zeros((T, 2, 3), dtype=np.float64)
        angv = np.zeros((T, 2, 3), dtype=np.float64)
        for t in range(T):
            z_L = z_touch - d_seq[t + 1]
            z_R = z_touch - 0.8 * d_seq[t + 1]
            pos[t, 0] = [0.0, 0.10, z_L]
            pos[t, 1] = [0.0, -0.10, z_R]
            com[t, 0] = pos[t, 0] + np.array([0.02, 0.0, -0.01])
            com[t, 1] = pos[t, 1] + np.array([0.02, 0.0, -0.01])
            linv[t, 0] = [0.0, 0.0, -u_seq[t + 1]]
            linv[t, 1] = [0.0, 0.0, -0.8 * u_seq[t + 1]]
        return {"pos": pos, "com": com, "quat": quat, "linv": linv, "angv": angv}

    if name == "tilted_eccentric":
        T = 60
        pos = np.zeros((T, 2, 3), dtype=np.float64)
        com = np.zeros((T, 2, 3), dtype=np.float64)
        quat = np.zeros((T, 2, 4), dtype=np.float64)
        linv = np.zeros((T, 2, 3), dtype=np.float64)
        angv = np.zeros((T, 2, 3), dtype=np.float64)
        for t in range(T):
            s = t * dt
            # Left: toe-down pitch + roll tilt; Right: heel-down pitch + opposite roll
            z_L = z_touch + 0.005 - 0.025 * math.sin(math.pi * s / (T * dt))
            z_R = z_touch + 0.003 - 0.020 * math.sin(math.pi * s / (T * dt))
            pitch_L = 0.22 * math.sin(4.0 * s) + 0.12
            roll_L = 0.15 * math.cos(3.0 * s)
            pitch_R = -0.18 * math.sin(4.0 * s) - 0.10
            roll_R = -0.14 * math.cos(3.0 * s)
            pos[t, 0] = [0.1 * s, 0.10, z_L]
            pos[t, 1] = [0.1 * s, -0.10, z_R]
            com[t, 0] = pos[t, 0] + np.array([0.03, 0.005, -0.012])
            com[t, 1] = pos[t, 1] + np.array([0.03, -0.005, -0.012])
            quat[t, 0] = _euler_xyz_to_quat_wxyz(roll_L, pitch_L, 0.0)
            quat[t, 1] = _euler_xyz_to_quat_wxyz(roll_R, pitch_R, 0.0)
            linv[t, 0] = [0.1, 0.02, -0.025 * (math.pi / (T * dt)) * math.cos(math.pi * s / (T * dt))]
            linv[t, 1] = [0.1, -0.02, -0.020 * (math.pi / (T * dt)) * math.cos(math.pi * s / (T * dt))]
            angv[t, 0] = [-0.45 * math.sin(3.0 * s), 0.88 * math.cos(4.0 * s), 0.0]
            angv[t, 1] = [0.42 * math.sin(3.0 * s), -0.72 * math.cos(4.0 * s), 0.0]
        return {"pos": pos, "com": com, "quat": quat, "linv": linv, "angv": angv}

    if name == "tangential_slip":
        T = 50
        pos = np.zeros((T, 2, 3), dtype=np.float64)
        com = np.zeros((T, 2, 3), dtype=np.float64)
        quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T, 2, 1))
        linv = np.zeros((T, 2, 3), dtype=np.float64)
        angv = np.zeros((T, 2, 3), dtype=np.float64)
        for t in range(T):
            s = t * dt
            d = 0.015 * min(1.0, (t + 1) / 15.0)
            vx = 0.6 * math.sin(6.0 * s) + 0.35
            vy = -0.25 * math.cos(5.0 * s)
            vz = -0.20 if t < 15 else 0.0
            pos[t, 0] = [0.2 * s, 0.10, z_touch - d]
            pos[t, 1] = [0.2 * s, -0.10, z_touch - 1.2 * d]
            com[t, 0] = pos[t, 0] + np.array([0.025, 0.0, -0.015])
            com[t, 1] = pos[t, 1] + np.array([0.025, 0.0, -0.015])
            linv[t, 0] = [vx, vy, vz]
            linv[t, 1] = [-0.8 * vx, 0.9 * vy, 1.2 * vz]
        return {"pos": pos, "com": com, "quat": quat, "linv": linv, "angv": angv}

    if name == "yaw_and_spin":
        T = 50
        pos = np.zeros((T, 2, 3), dtype=np.float64)
        com = np.zeros((T, 2, 3), dtype=np.float64)
        quat = np.zeros((T, 2, 4), dtype=np.float64)
        linv = np.zeros((T, 2, 3), dtype=np.float64)
        angv = np.zeros((T, 2, 3), dtype=np.float64)
        for t in range(T):
            s = t * dt
            yaw_L = math.pi / 4.0 + 1.2 * s
            yaw_R = -math.pi / 2.0 - 0.9 * s
            d = 0.018 * math.sin(math.pi * (t + 1) / (T + 5))
            pos[t, 0] = [0.05, 0.12, z_touch - d]
            pos[t, 1] = [-0.05, -0.12, z_touch - d]
            com[t, 0] = pos[t, 0] + np.array([0.015, 0.004, -0.01])
            com[t, 1] = pos[t, 1] + np.array([0.015, -0.004, -0.01])
            quat[t, 0] = _euler_xyz_to_quat_wxyz(0.08, -0.06, yaw_L)
            quat[t, 1] = _euler_xyz_to_quat_wxyz(-0.08, 0.06, yaw_R)
            linv[t, 0] = [0.25, 0.15, -0.12 * math.cos(math.pi * (t + 1) / (T + 5))]
            linv[t, 1] = [-0.20, 0.18, -0.12 * math.cos(math.pi * (t + 1) / (T + 5))]
            angv[t, 0] = [0.3, -0.4, 1.2]
            angv[t, 1] = [-0.3, 0.4, -0.9]
        return {"pos": pos, "com": com, "quat": quat, "linv": linv, "angv": angv}

    if name == "mirror_symmetry":
        T = 40
        pos = np.zeros((T, 2, 3), dtype=np.float64)
        com = np.zeros((T, 2, 3), dtype=np.float64)
        quat = np.zeros((T, 2, 4), dtype=np.float64)
        linv = np.zeros((T, 2, 3), dtype=np.float64)
        angv = np.zeros((T, 2, 3), dtype=np.float64)
        for t in range(T):
            s = t * dt
            d = 0.020 * math.sin(math.pi * (t + 1) / (T + 2))
            roll = 0.12 * math.sin(5.0 * s)
            pitch = 0.10 * math.cos(4.0 * s)
            yaw = 0.25 * math.sin(3.0 * s)
            pos[t, 0] = [0.1 * s, 0.11, z_touch - d]
            pos[t, 1] = [0.1 * s, -0.11, z_touch - d]
            com[t, 0] = pos[t, 0] + np.array([0.02, 0.004, -0.01])
            com[t, 1] = pos[t, 1] + np.array([0.02, -0.004, -0.01])
            quat[t, 0] = _euler_xyz_to_quat_wxyz(roll, pitch, yaw)
            quat[t, 1] = _euler_xyz_to_quat_wxyz(-roll, pitch, -yaw)
            linv[t, 0] = [0.30, 0.12, -0.15 * math.cos(math.pi * (t + 1) / (T + 2))]
            linv[t, 1] = [0.30, -0.12, -0.15 * math.cos(math.pi * (t + 1) / (T + 2))]
            angv[t, 0] = [0.4, 0.25, 0.6]
            angv[t, 1] = [-0.4, 0.25, -0.6]
        return {"pos": pos, "com": com, "quat": quat, "linv": linv, "angv": angv}

    raise ValueError(f"Unknown scenario: {name}")


def run_line_b_parity(
    device: torch.device,
    dtype: torch.dtype,
    water_content: int = 25,
    dt: float = 0.005,
) -> Dict[str, Any]:
    _, frozen_params, FrozenG1SoleGeometry, FrozenMudFootConfig, FrozenZonedMudFoot, used_mujoco_stub = (
        _load_frozen_cpu_classes()
    )
    tol_key = "float64" if dtype == torch.float64 else "float32"
    tols = PARITY_TOLERANCES[tol_key]

    ref_cfg = FrozenMudFootConfig(params=frozen_params.TABLE_S1_VERTICAL[water_content])
    gpu_cfg = BatchedMudFootConfig(params=TABLE_S1_VERTICAL[water_content])

    scenarios = ("vertical_cycle", "tilted_eccentric", "tangential_slip", "yaw_and_spin", "mirror_symmetry")
    results: Dict[str, Any] = {}
    all_passed = True

    for sc_name in scenarios:
        traj = _make_foot_scenario(sc_name, dt=dt)
        T = traj["pos"].shape[0]
        ref_feet = [FrozenZonedMudFoot(ref_cfg, sole=FrozenG1SoleGeometry()), FrozenZonedMudFoot(ref_cfg, sole=FrozenG1SoleGeometry())]
        gpu_model = BatchedDualFootMudModel(num_envs=1, cfg=gpu_cfg, sole=G1SoleGeometry(), device=device, dtype=dtype)

        ref_F = np.zeros((T, 2, 3), dtype=np.float64)
        ref_tau = np.zeros((T, 2, 3), dtype=np.float64)
        ref_Fmud = np.zeros((T, 2), dtype=np.float64)
        ref_Fsuc = np.zeros((T, 2), dtype=np.float64)
        ref_depth = np.zeros((T, 2), dtype=np.float64)
        ref_area = np.zeros((T, 2), dtype=np.float64)

        cand_F = np.zeros_like(ref_F)
        cand_tau = np.zeros_like(ref_tau)
        cand_Fmud = np.zeros_like(ref_Fmud)
        cand_Fsuc = np.zeros_like(ref_Fsuc)
        cand_depth = np.zeros_like(ref_depth)
        cand_area = np.zeros_like(ref_area)

        for t in range(T):
            for fi in range(2):
                R = _quat_np_to_rotmat(traj["quat"][t, fi])
                w = ref_feet[fi].compute_wrench(
                    traj["pos"][t, fi], R.reshape(-1), traj["com"][t, fi],
                    traj["linv"][t, fi], traj["angv"][t, fi], dt,
                )
                ref_F[t, fi] = w["F_total_w"]
                ref_tau[t, fi] = w["tau_total_w"]
                ref_Fmud[t, fi] = w["F_mud_z"]
                ref_Fsuc[t, fi] = w["F_suction_z"]
                ref_depth[t, fi] = w["max_depth_m"]
                ref_area[t, fi] = w["submerged_area_m2"]

            out = gpu_model.step(
                torch.as_tensor(traj["pos"][t : t + 1], device=device, dtype=dtype),
                torch.as_tensor(traj["quat"][t : t + 1], device=device, dtype=dtype),
                torch.as_tensor(traj["linv"][t : t + 1], device=device, dtype=dtype),
                torch.as_tensor(traj["angv"][t : t + 1], device=device, dtype=dtype),
                dt,
                foot_com_pos_w=torch.as_tensor(traj["com"][t : t + 1], device=device, dtype=dtype),
            )
            cand_F[t] = out.F_total_w[0].detach().cpu().numpy()
            cand_tau[t] = out.tau_total_w[0].detach().cpu().numpy()
            cand_Fmud[t] = out.F_mud_z[0].detach().cpu().numpy()
            cand_Fsuc[t] = out.F_suction_z[0].detach().cpu().numpy()
            cand_depth[t] = out.max_depth_m[0].detach().cpu().numpy()
            cand_area[t] = out.submerged_area_m2[0].detach().cpu().numpy()

        m_F = _metric_stats(cand_F, ref_F, dt, tols["force_N"])
        m_tau = _metric_stats(cand_tau, ref_tau, dt, tols["torque_Nm"])
        m_Fmud = _metric_stats(cand_Fmud, ref_Fmud, dt, tols["force_N"])
        m_Fsuc = _metric_stats(cand_Fsuc, ref_Fsuc, dt, tols["force_N"])
        m_depth = _metric_stats(cand_depth, ref_depth, dt, tols["depth_m"])
        m_area = _metric_stats(cand_area, ref_area, dt, tols["area_m2"])

        imp_ref = np.sum(ref_F, axis=0) * dt
        imp_cand = np.sum(cand_F, axis=0) * dt
        imp_abs = float(np.max(np.abs(imp_cand - imp_ref)))
        imp_tol = tols["impulse_Ns"]
        imp_pass = bool(np.all(np.abs(imp_cand - imp_ref) <= imp_tol["atol"] + imp_tol["rtol"] * np.abs(imp_ref)))

        sc_pass = all(x["passed"] for x in (m_F, m_tau, m_Fmud, m_Fsuc, m_depth, m_area)) and imp_pass
        extra: Dict[str, Any] = {}
        if sc_name == "mirror_symmetry":
            # Left/Right mirror check: Fx, Fz, tau_y equal; Fy, tau_x, tau_z opposite
            f_sym_err = max(
                float(np.max(np.abs(cand_F[:, 0, 0] - cand_F[:, 1, 0]))),
                float(np.max(np.abs(cand_F[:, 0, 1] + cand_F[:, 1, 1]))),
                float(np.max(np.abs(cand_F[:, 0, 2] - cand_F[:, 1, 2]))),
            )
            tau_sym_err = max(
                float(np.max(np.abs(cand_tau[:, 0, 0] + cand_tau[:, 1, 0]))),
                float(np.max(np.abs(cand_tau[:, 0, 1] - cand_tau[:, 1, 1]))),
                float(np.max(np.abs(cand_tau[:, 0, 2] + cand_tau[:, 1, 2]))),
            )
            sym_pass = (f_sym_err <= tols["force_N"]["atol"]) and (tau_sym_err <= tols["torque_Nm"]["atol"])
            extra["mirror_symmetry"] = {
                "max_force_asym_N": f_sym_err,
                "max_torque_asym_Nm": tau_sym_err,
                "passed": sym_pass,
            }
            sc_pass = sc_pass and sym_pass

        all_passed = all_passed and sc_pass
        results[sc_name] = {
            "passed": sc_pass,
            "num_steps": T,
            "F_total_w": m_F,
            "tau_total_w": m_tau,
            "F_mud_z": m_Fmud,
            "F_suction_z": m_Fsuc,
            "max_depth_m": m_depth,
            "submerged_area_m2": m_area,
            "impulse_max_abs_err_Ns": imp_abs,
            "impulse_passed": imp_pass,
            **extra,
        }

    # Multi-env isolation + partial reset test (E=4, reset env [1, 3] at step 20)
    sc_list = ["vertical_cycle", "tilted_eccentric", "tangential_slip", "yaw_and_spin"]
    trajs = [_make_foot_scenario(n, dt=dt) for n in sc_list]
    T_iso = min(tr["pos"].shape[0] for tr in trajs)
    reset_step = 20
    reset_ids = [1, 3]

    batched = BatchedDualFootMudModel(num_envs=4, cfg=gpu_cfg, sole=G1SoleGeometry(), device=device, dtype=dtype)
    singles = [
        BatchedDualFootMudModel(num_envs=1, cfg=gpu_cfg, sole=G1SoleGeometry(), device=device, dtype=dtype)
        for _ in range(4)
    ]

    max_iso_F_err = 0.0
    max_iso_tau_err = 0.0
    reset_state_clean = True
    for t in range(T_iso):
        if t == reset_step:
            batched.reset(reset_ids)
            for rid in reset_ids:
                singles[rid].reset()
            # Verify reset envs have exact zero/default states
            for rid in reset_ids:
                if (
                    bool(batched.channels.in_contact[rid].any().item())
                    or float(torch.max(torch.abs(batched.channels.xi[rid] - 1.0)).item()) != 0.0
                    or float(torch.max(torch.abs(batched.channels.q[rid])).item()) != 0.0
                    or float(torch.max(torch.abs(batched.channels.s[rid])).item()) != 0.0
                    or float(torch.max(torch.abs(batched.prev_d[rid])).item()) != 0.0
                    or float(torch.max(torch.abs(batched.prev_u[rid])).item()) != 0.0
                ):
                    reset_state_clean = False

        pos_b = torch.as_tensor(np.stack([tr["pos"][t] for tr in trajs], axis=0), device=device, dtype=dtype)
        com_b = torch.as_tensor(np.stack([tr["com"][t] for tr in trajs], axis=0), device=device, dtype=dtype)
        quat_b = torch.as_tensor(np.stack([tr["quat"][t] for tr in trajs], axis=0), device=device, dtype=dtype)
        linv_b = torch.as_tensor(np.stack([tr["linv"][t] for tr in trajs], axis=0), device=device, dtype=dtype)
        angv_b = torch.as_tensor(np.stack([tr["angv"][t] for tr in trajs], axis=0), device=device, dtype=dtype)

        out_b = batched.step(pos_b, quat_b, linv_b, angv_b, dt, foot_com_pos_w=com_b)
        for ei in range(4):
            out_s = singles[ei].step(
                pos_b[ei : ei + 1], quat_b[ei : ei + 1], linv_b[ei : ei + 1], angv_b[ei : ei + 1],
                dt, foot_com_pos_w=com_b[ei : ei + 1],
            )
            max_iso_F_err = max(max_iso_F_err, float(torch.max(torch.abs(out_b.F_total_w[ei] - out_s.F_total_w[0])).item()))
            max_iso_tau_err = max(max_iso_tau_err, float(torch.max(torch.abs(out_b.tau_total_w[ei] - out_s.tau_total_w[0])).item()))

    iso_f_tol = 1e-12 if dtype == torch.float64 else 1e-4
    iso_tau_tol = 1e-12 if dtype == torch.float64 else 1e-5
    iso_pass = reset_state_clean and (max_iso_F_err <= iso_f_tol) and (max_iso_tau_err <= iso_tau_tol)
    all_passed = all_passed and iso_pass
    results["multi_env_isolation_and_partial_reset"] = {
        "passed": iso_pass,
        "num_envs": 4,
        "reset_step": reset_step,
        "reset_ids": reset_ids,
        "reset_state_clean": reset_state_clean,
        "max_F_isolation_err_N": max_iso_F_err,
        "max_tau_isolation_err_Nm": max_iso_tau_err,
    }

    # Diagnostic comparison: E4 0.6kg implicit viscous approximation vs raw D4-A viscous term
    traj_v = _make_foot_scenario("vertical_cycle", dt=dt)
    m_imp = BatchedDualFootMudModel(num_envs=1, cfg=BatchedMudFootConfig(params=TABLE_S1_VERTICAL[water_content], use_viscous_implicit_06kg=True), device=device, dtype=dtype)
    m_raw = BatchedDualFootMudModel(num_envs=1, cfg=BatchedMudFootConfig(params=TABLE_S1_VERTICAL[water_content], use_viscous_implicit_06kg=False), device=device, dtype=dtype)
    fz_imp, fz_raw = [], []
    for t in range(traj_v["pos"].shape[0]):
        o1 = m_imp.step(
            torch.as_tensor(traj_v["pos"][t : t + 1], device=device, dtype=dtype),
            torch.as_tensor(traj_v["quat"][t : t + 1], device=device, dtype=dtype),
            torch.as_tensor(traj_v["linv"][t : t + 1], device=device, dtype=dtype),
            torch.as_tensor(traj_v["angv"][t : t + 1], device=device, dtype=dtype),
            dt, foot_com_pos_w=torch.as_tensor(traj_v["com"][t : t + 1], device=device, dtype=dtype),
        )
        o2 = m_raw.step(
            torch.as_tensor(traj_v["pos"][t : t + 1], device=device, dtype=dtype),
            torch.as_tensor(traj_v["quat"][t : t + 1], device=device, dtype=dtype),
            torch.as_tensor(traj_v["linv"][t : t + 1], device=device, dtype=dtype),
            torch.as_tensor(traj_v["angv"][t : t + 1], device=device, dtype=dtype),
            dt, foot_com_pos_w=torch.as_tensor(traj_v["com"][t : t + 1], device=device, dtype=dtype),
        )
        fz_imp.append(float(o1.F_mud_z[0, 0].item()))
        fz_raw.append(float(o2.F_mud_z[0, 0].item()))

    results["diagnostic_viscous_06kg_vs_raw_d4a"] = {
        "note": "Diagnostic only (not pass/fail); documents E4 0.6kg implicit dashpot vs raw D4-A viscous term for M2 verification",
        "peak_Fz_06kg_N": round(float(np.max(fz_imp)), 4),
        "peak_Fz_raw_N": round(float(np.max(fz_raw)), 4),
        "impulse_06kg_Ns": round(float(np.sum(fz_imp) * dt), 6),
        "impulse_raw_Ns": round(float(np.sum(fz_raw) * dt), 6),
        "max_abs_diff_N": round(float(np.max(np.abs(np.asarray(fz_imp) - np.asarray(fz_raw)))), 4),
    }

    return {
        "line": "B_zoned_foot_E4_4x2",
        "water_content_pct": water_content,
        "used_mujoco_import_stub": used_mujoco_stub,
        "passed": all_passed,
        "cases": results,
    }


def check_hot_path_purity() -> Dict[str, Any]:
    """AST verification that step() hot paths have no loops or host-device transfers."""
    import ast
    import textwrap

    forbidden_attrs = {"item", "cpu", "numpy", "tolist"}
    loop_nodes = (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)
    checked = {}
    all_ok = True
    for cls in (BatchedScalarMudChannel, BatchedDualFootMudModel):
        src = textwrap.dedent(inspect.getsource(cls.step))
        tree = ast.parse(src)
        hits: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, loop_nodes):
                hits.append(f"{type(node).__name__}@line{getattr(node, 'lineno', '?')}")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                hits.append(f".{node.attr}@line{getattr(node, 'lineno', '?')}")
        ok = len(hits) == 0
        all_ok = all_ok and ok
        checked[f"{cls.__name__}.step"] = {"passed": ok, "forbidden_hits": hits}
    return {"passed": all_ok, "methods": checked}


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# M1 Batched PyTorch Mud Model Parity Report",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Device / Dtype**: `{report['device']}` / `{report['dtype']}`",
        f"- **PyTorch**: `{report['torch_version']}` (CUDA available: `{report['cuda_available']}`)",
        f"- **Overall Passed**: `{report['passed']}`",
        f"- **Hot-Path Purity (no loops / no host round-trips)**: `{report['hot_path_purity']['passed']}`",
        "",
        "## Fixed A Priori Tolerances",
        "",
        "| Quantity | atol | rtol |",
        "|---|---:|---:|",
    ]
    for q, t in report["tolerances"].items():
        lines.append(f"| `{q}` | `{t['atol']:.2e}` | `{t['rtol']:.2e}` |")

    lines.extend(["", "## Line A: Exact Vertical D4-A (`core.py::ScalarMudChannel`)", ""])
    lines.append("| Water | Passed | max|Δσ_tot| (Pa) | max|ΔFz| (N) | max|Δξ| | max|Δq| (Pa) | max|Δs| (Pa) | |ΔJ_z| (N·s) | Event Mismatches |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for wc, c in report["line_a"]["cases"].items():
        m = c["metrics"]
        ev = c["event_mismatches"]
        lines.append(
            f"| {wc} | {c['passed']} | {m['sigma_tot']['max_abs_err']:.3e} | "
            f"{m['Fz']['max_abs_err']:.3e} | {m['xi']['max_abs_err']:.3e} | "
            f"{m['q']['max_abs_err']:.3e} | {m['s']['max_abs_err']:.3e} | "
            f"{c['impulse_Fz_Ns']['abs_err']:.3e} | `{ev}` |"
        )

    lines.extend(["", "## Line B: Dual-Foot 4x2 E4 Engineering Model (`e4_mujoco/mud_coupling.py::ZonedMudFoot`)", ""])
    lines.append("| Scenario | Passed | max|ΔF| (N) | max|Δτ| (N·m) | max|ΔF_mud_z| (N) | max|ΔF_suc_z| (N) | max|ΔJ| (N·s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for sc, c in report["line_b"]["cases"].items():
        if sc in ("multi_env_isolation_and_partial_reset", "diagnostic_viscous_06kg_vs_raw_d4a"):
            continue
        lines.append(
            f"| `{sc}` | {c['passed']} | {c['F_total_w']['max_abs_err']:.3e} | "
            f"{c['tau_total_w']['max_abs_err']:.3e} | {c['F_mud_z']['max_abs_err']:.3e} | "
            f"{c['F_suction_z']['max_abs_err']:.3e} | {c['impulse_max_abs_err_Ns']:.3e} |"
        )
    iso = report["line_b"]["cases"]["multi_env_isolation_and_partial_reset"]
    lines.extend([
        "",
        f"- **Multi-env Isolation & Partial Reset**: passed=`{iso['passed']}`, "
        f"reset_state_clean=`{iso['reset_state_clean']}`, "
        f"max|ΔF|=`{iso['max_F_isolation_err_N']:.3e}` N, max|Δτ|=`{iso['max_tau_isolation_err_Nm']:.3e}` N·m",
    ])
    diag = report["line_b"]["cases"]["diagnostic_viscous_06kg_vs_raw_d4a"]
    lines.append(
        f"- **Diagnostic (0.6 kg implicit vs raw D4-A viscous)**: peak Fz `{diag['peak_Fz_06kg_N']}` vs `{diag['peak_Fz_raw_N']}` N, "
        f"impulse `{diag['impulse_06kg_Ns']}` vs `{diag['impulse_raw_Ns']}` N·s"
    )
    lines.extend(["", "## Unverified Scope", ""])
    for item in report["unverified_items"]:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


def run_parity_suite(
    device_str: str = "cpu",
    dtype_str: str = "float64",
    water_contents: Sequence[int] = (25, 35, 45),
    dt: float = 0.005,
) -> Dict[str, Any]:
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device={device_str!r}, but torch.cuda.is_available() is False")
    device = torch.device(device_str)
    dtype = torch.float64 if dtype_str == "float64" else torch.float32

    line_a = run_line_a_parity(device=device, dtype=dtype, water_contents=water_contents, dt=dt)
    line_b = run_line_b_parity(device=device, dtype=dtype, water_content=int(water_contents[0]), dt=dt)
    hot = check_hot_path_purity()

    unverified = [
        "Isaac Lab / PhysX live external force injection, substep timing, and closed-loop G1 policy rollout (deferred to M2/M3).",
        "0.6 kg equivalent ankle damping approximation validity in Isaac Lab closed-loop dynamics (must be verified in M2).",
        "Arbitrary 3D horizontal turning mud constitutive law (only bounded tangential engineering control is implemented).",
    ]
    if device.type != "cuda":
        unverified.insert(
            0,
            "CUDA float32 execution not run in this invocation (run with `--device cuda --dtype float32` on a CUDA-enabled PyTorch host).",
        )

    passed = bool(line_a["passed"] and line_b["passed"] and hot["passed"])
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "dtype": dtype_str,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "tolerances": PARITY_TOLERANCES[dtype_str],
        "hot_path_purity": hot,
        "line_a": line_a,
        "line_b": line_b,
        "unverified_items": unverified,
        "passed": passed,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="Target torch device: cpu or cuda / cuda:0.")
    parser.add_argument("--dtype", choices=("float64", "float32"), default="float64", help="Floating precision.")
    parser.add_argument("--water-contents", type=int, nargs="+", default=[25, 35, 45], help="Water content pct list.")
    parser.add_argument("--dt", type=float, default=0.005, help="Physics substep dt in seconds (default 0.005).")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save JSON error report.")
    parser.add_argument("--output-md", type=Path, default=None, help="Optional path to save Markdown error report.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = run_parity_suite(
        device_str=args.device,
        dtype_str=args.dtype,
        water_contents=args.water_contents,
        dt=args.dt,
    )
    md = render_markdown_report(report)
    print(md, flush=True)
    if args.output_json:
        p = args.output_json.expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved JSON report -> {p}", flush=True)
    if args.output_md:
        p = args.output_md.expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
        print(f"Saved Markdown report -> {p}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
