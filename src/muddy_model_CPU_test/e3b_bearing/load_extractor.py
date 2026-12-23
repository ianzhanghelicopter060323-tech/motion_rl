"""E3b G1 foot geometry (from official g1_minimal.usd) and server load extraction utilities."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class G1SoleGeometry:
    """Official g1_minimal.usd ankle_roll_link/Cube geometry in ankle frame (SI, m)."""
    x_min: float = -0.06563756
    x_max: float = 0.13747166
    y_half: float = 0.03273462
    z_sole: float = -0.034424

    @property
    def length(self) -> float:
        return self.x_max - self.x_min  # 0.20310922 m

    @property
    def width(self) -> float:
        return 2.0 * self.y_half        # 0.06546924 m

    @property
    def flat_area(self) -> float:
        return self.length * self.width  # 0.013297407 m^2


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert IsaacLab wxyz quaternion (..., 4) to 3x3 rotation matrix (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def effective_sole_area_tilted(
    ankle_pos_w: np.ndarray,
    ankle_quat_wxyz: np.ndarray,
    mud_surface_z: float = 0.0,
    sole: G1SoleGeometry = G1SoleGeometry(),
    nx: int = 12,
    ny: int = 4,
) -> Tuple[float, float, float]:
    """Estimate submerged horizontal projected area of tilted G1 sole below mud_surface_z.

    Returns (submerged_proj_area_m2, max_submerged_depth_m, cos_tilt).
    """
    R = quat_wxyz_to_rotmat(ankle_quat_wxyz)
    cos_tilt = max(0.0, float(abs(R[2, 2])))
    # Grid cell centers in ankle frame
    xs = np.linspace(sole.x_min, sole.x_max, nx + 1)
    ys = np.linspace(-sole.y_half, sole.y_half, ny + 1)
    xc = 0.5 * (xs[:-1] + xs[1:])
    yc = 0.5 * (ys[:-1] + ys[1:])
    XX, YY = np.meshgrid(xc, yc, indexing="ij")
    pts_local = np.stack([XX.ravel(), YY.ravel(), np.full(nx * ny, sole.z_sole)], axis=-1)
    pts_world_z = ankle_pos_w[2] + pts_local @ R[2, :]
    depths = mud_surface_z - pts_world_z
    submerged = depths > 0.0
    if not np.any(submerged):
        return 0.0, 0.0, cos_tilt
    cell_area = sole.flat_area / (nx * ny)
    proj_area = float(np.sum(submerged)) * cell_area * cos_tilt
    return proj_area, float(np.max(depths)), cos_tilt


def extract_g1_load_profile(
    npz_path: Path,
    meta_path: Path,
    env_idx: int = 0,
    startup_window_s: float = 1.0,
    contact_force_thresh_N: float = 5.0,
    other_collision_thresh_N: float = 5.0,
) -> Dict[str, Any]:
    """Extract clean stance load profile, gait phases, Newton check, and F_req from E3a npz."""
    data = np.load(npz_path)
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))

    valid = data["valid"][:, env_idx].astype(bool)
    if not np.any(valid):
        raise ValueError(f"Env {env_idx} has zero valid substeps in {npz_path}")

    t = data["time_s"][valid].astype(np.float64)
    dt = float(meta.get("physics_dt_s", np.median(data["dt_s"][valid])))
    g = abs(float(meta.get("gravity_mps2", [0.0, 0.0, -9.81])[2]))
    mass = data["total_mass_kg"][valid, env_idx].astype(np.float64)
    mg = float(np.median(mass) * g)

    fL_z = data["foot_forces_w"][valid, env_idx, 0, 2].astype(np.float64)
    fR_z = data["foot_forces_w"][valid, env_idx, 1, 2].astype(np.float64)
    f_other_z = data["other_net_force_w"][valid, env_idx, 2].astype(np.float64)
    other_max = data["other_force_max_norm"][valid, env_idx].astype(np.float64)
    com_vel_z = data["com_vel_w"][valid, env_idx, 2].astype(np.float64)
    foot_pos = data["foot_pos_w"][valid, env_idx]       # (T, 2, 3)
    foot_quat = data["foot_quat_wxyz"][valid, env_idx]  # (T, 2, 4)

    # Backward-difference COM acceleration matching PhysX substep impulse
    a_bwd_z = np.zeros_like(com_vel_z)
    if len(com_vel_z) >= 2:
        a_bwd_z[1:] = (com_vel_z[1:] - com_vel_z[:-1]) / dt
        a_bwd_z[0] = a_bwd_z[1]

    f_tot_z = fL_z + fR_z + f_other_z
    newton_res_z = f_tot_z - mass * (g + a_bwd_z)

    # Separate startup transient vs steady-state clean walking (no other-body collision)
    t_rel = t - t[0]
    in_startup = t_rel < startup_window_s
    other_hit = other_max > other_collision_thresh_N
    clean_steady = (~in_startup) & (~other_hit)

    # Contact states & support durations
    cL = fL_z > contact_force_thresh_N
    cR = fR_z > contact_force_thresh_N
    single_L = cL & (~cR) & clean_steady
    single_R = cR & (~cL) & clean_steady
    double_sup = cL & cR & clean_steady

    def _run_durations(mask: np.ndarray) -> List[float]:
        durs = []
        run = 0
        for v in mask:
            if v:
                run += 1
            elif run > 0:
                durs.append(run * dt)
                run = 0
        if run > 0:
            durs.append(run * dt)
        return durs

    # Stance-foot F_req on rigid ground: F_req_L = m*(g + a_z) - fR_z - f_other_z (when L is in stance)
    F_req_L_rigid = np.where(cL, mass * (g + a_bwd_z) - fR_z - f_other_z, 0.0)
    F_req_R_rigid = np.where(cR, mass * (g + a_bwd_z) - fL_z - f_other_z, 0.0)

    # Verify F_req_rigid matches measured stance foot force (residual == Newton closure error)
    stance_L_clean = cL & clean_steady & (np.arange(len(t)) > 0)
    stance_R_clean = cR & clean_steady & (np.arange(len(t)) > 0)
    f_req_errs = []
    if np.any(stance_L_clean):
        f_req_errs.append(F_req_L_rigid[stance_L_clean] - fL_z[stance_L_clean])
    if np.any(stance_R_clean):
        f_req_errs.append(F_req_R_rigid[stance_R_clean] - fR_z[stance_R_clean])
    f_req_vs_foot_rms = (
        float(np.sqrt(np.mean(np.concatenate(f_req_errs) ** 2))) if f_req_errs else 0.0
    )

    # Full-step segmentation: complete stance intervals (rising edge -> falling edge)
    # strictly inside clean_steady (no startup, no other-body collision, no boundary truncation)
    def _segment_complete_steps(
        c_foot: np.ndarray,
        c_contra: np.ndarray,
        f_foot: np.ndarray,
        F_req_foot: np.ndarray,
        cos_tilt: np.ndarray,
        foot_label: str,
    ) -> List[Dict[str, Any]]:
        steps: List[Dict[str, Any]] = []
        n = len(c_foot)
        i = 0
        while i < n:
            if c_foot[i]:
                start = i
                while i < n and c_foot[i]:
                    i += 1
                end = i  # exclusive
                # Must be complete (not touching array start/end) and entirely clean_steady
                if start > 0 and end < n and bool(np.all(clean_steady[start:end])):
                    dur = (end - start) * dt
                    if dur >= 0.05:  # filter 1-2 substep contact chatter
                        t_seg = t_rel[start:end] - t_rel[start]
                        # Track contralateral toe-off window overlapping this stance step
                        contra_touch = c_contra[start:end]
                        ds_substeps = int(np.sum(contra_touch))
                        steps.append({
                            "foot": foot_label,
                            "start_idx": int(start),
                            "end_idx": int(end),
                            "t_start_s": round(float(t_rel[start]), 4),
                            "duration_s": round(float(dur), 4),
                            "double_support_s": round(float(ds_substeps * dt), 4),
                            "single_support_s": round(float((end - start - ds_substeps) * dt), 4),
                            "peak_Fz_N": round(float(np.max(f_foot[start:end])), 3),
                            "peak_F_req_N": round(float(np.max(F_req_foot[start:end])), 3),
                            "mean_F_req_N": round(float(np.mean(F_req_foot[start:end])), 3),
                            "impulse_Ns": round(float(np.sum(F_req_foot[start:end]) * dt), 3),
                            "min_cos_tilt": round(float(np.min(cos_tilt[start:end])), 4),
                            "t_local_s": t_seg,
                            "F_req_rigid_N": F_req_foot[start:end].copy(),
                            "f_foot_z_N": f_foot[start:end].copy(),
                            "cos_tilt": cos_tilt[start:end].copy(),
                            "contra_in_contact": contra_touch.copy(),
                        })
            else:
                i += 1
        return steps

    # Tilted sole flat-equivalent projection cos(tilt) during clean stance
    R_L = quat_wxyz_to_rotmat(foot_quat[:, 0, :])
    R_R = quat_wxyz_to_rotmat(foot_quat[:, 1, :])
    cos_tilt_L = np.abs(R_L[:, 2, 2])
    cos_tilt_R = np.abs(R_R[:, 2, 2])

    steps_L = _segment_complete_steps(cL, cR, fL_z, F_req_L_rigid, cos_tilt_L, "L")
    steps_R = _segment_complete_steps(cR, cL, fR_z, F_req_R_rigid, cos_tilt_R, "R")
    complete_steps = sorted(steps_L + steps_R, key=lambda d: d["start_idx"])

    # Swing clearance (swing ankle z minus stance ankle z during clean single support)
    clearances = []
    if np.any(single_L):
        clearances.extend((foot_pos[single_L, 1, 2] - foot_pos[single_L, 0, 2]).tolist())
    if np.any(single_R):
        clearances.extend((foot_pos[single_R, 0, 2] - foot_pos[single_R, 1, 2]).tolist())

    summary = {
        "env_idx": env_idx,
        "duration_valid_s": round(float(t[-1] - t[0]), 4),
        "dt_s": dt,
        "total_mass_kg": round(float(np.median(mass)), 5),
        "mg_N": round(mg, 3),
        "startup_max_Fz_L_N": round(float(np.max(fL_z[in_startup])) if np.any(in_startup) else 0.0, 3),
        "startup_max_Fz_R_N": round(float(np.max(fR_z[in_startup])) if np.any(in_startup) else 0.0, 3),
        "steady_max_Fz_L_N": round(float(np.max(fL_z[clean_steady])) if np.any(clean_steady) else 0.0, 3),
        "steady_max_Fz_R_N": round(float(np.max(fR_z[clean_steady])) if np.any(clean_steady) else 0.0, 3),
        "steady_p95_Fz_stance_N": round(
            float(np.percentile(np.concatenate([fL_z[cL & clean_steady], fR_z[cR & clean_steady]]), 95))
            if np.any((cL | cR) & clean_steady) else 0.0, 3
        ),
        "other_collision_substeps": int(np.sum(other_hit)),
        "newton_bwd_rms_steady_N": round(
            float(np.sqrt(np.mean(newton_res_z[clean_steady & (np.arange(len(t)) > 0)] ** 2)))
            if np.any(clean_steady) else 0.0, 4
        ),
        "F_req_vs_foot_rms_N": round(f_req_vs_foot_rms, 4),
        "n_complete_clean_steps_L": len(steps_L),
        "n_complete_clean_steps_R": len(steps_R),
        "max_single_support_s": round(
            max(_run_durations(single_L) + _run_durations(single_R) + [0.0]), 4
        ),
        "mean_double_support_s": round(
            float(np.mean(_run_durations(double_sup))) if _run_durations(double_sup) else 0.0, 4
        ),
        "max_swing_clearance_m": round(float(np.max(clearances)) if clearances else 0.0, 4),
        "min_stance_cos_tilt": round(
            float(np.min(np.concatenate([cos_tilt_L[cL & clean_steady], cos_tilt_R[cR & clean_steady]])))
            if np.any((cL | cR) & clean_steady) else 1.0, 4
        ),
    }

    return {
        "summary": summary,
        "t_s": t_rel,
        "dt_s": dt,
        "mass_kg": mass,
        "fL_z": fL_z,
        "fR_z": fR_z,
        "F_req_L_rigid": F_req_L_rigid,
        "F_req_R_rigid": F_req_R_rigid,
        "cL": cL,
        "cR": cR,
        "clean_steady": clean_steady,
        "cos_tilt_L": cos_tilt_L,
        "cos_tilt_R": cos_tilt_R,
        "complete_steps": complete_steps,
    }


def build_assumed_contralateral_suction_pulse(
    t_local_s: np.ndarray,
    contra_in_contact: np.ndarray,
    sigma_Y_Pa: float,
    sole_area_m2: float = G1SoleGeometry().flat_area,
    retract_window_s: float = 0.08,
    multiplier: float = 1.0,
) -> np.ndarray:
    """[ASSUMED / UNVERIFIED BY E2] Contralateral push->retract suction load perturbation.

    Models a downward suction pulse on the lifting rear foot immediately after its toe-off
    (rising from 0 -> multiplier * sigma_Y * S_e and decaying over retract_window_s), which
    adds extra downward load to the front stance foot's F_req(t).

    WARNING: E2 suction validation is NOT accepted (证据不足). This pulse is strictly an
    explicit perturbation / sensitivity group, NOT an experimentally validated suction force.
    """
    pulse = np.zeros_like(t_local_s, dtype=np.float64)
    if multiplier <= 0.0 or sigma_Y_Pa <= 0.0 or len(t_local_s) < 2:
        return pulse

    # Find contralateral toe-off (last contact index inside this front-foot stance step)
    in_c = np.where(contra_in_contact)[0]
    t_toeoff = float(t_local_s[in_c[-1]]) if len(in_c) > 0 else float(t_local_s[0])

    # Smooth half-sine suction pulse starting at contralateral toe-off over retract_window_s
    peak_N = multiplier * sigma_Y_Pa * sole_area_m2
    dt_after = t_local_s - t_toeoff
    mask = (dt_after >= 0.0) & (dt_after <= retract_window_s)
    if np.any(mask):
        pulse[mask] = peak_N * np.sin(math.pi * dt_after[mask] / retract_window_s)
    return pulse
