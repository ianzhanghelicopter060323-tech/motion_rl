"""Offline fast validator for E3a Isaac Lab substep foot-force & COM recordings.

Usage:
    python3 validate_g1_loads.py <npz_path> <meta_json_path>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


REQUIRED_KEYS = (
    "time_s", "dt_s", "control_step", "substep_idx",
    "foot_forces_w", "other_net_force_w", "other_force_max_norm",
    "com_pos_w", "com_vel_w", "com_acc_fd_w", "total_mass_kg",
    "foot_pos_w", "foot_quat_wxyz", "foot_lin_vel_w", "foot_ang_vel_w",
    "root_pos_w", "root_quat_wxyz", "root_lin_vel_w", "root_ang_vel_w",
    "joint_pos", "joint_vel", "action", "command",
    "valid", "terminated", "time_out",
)


def validate_dataset(
    npz_path: Path,
    meta_path: Path,
    newton_residual_warn_ratio: float = 0.25,
) -> Dict[str, Any]:
    """Validate shapes, finiteness, sensor refresh rate, reset isolation, and Newton F=m(g+a)."""
    errors: List[str] = []
    warnings: List[str] = []

    data = np.load(npz_path)
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))

    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        errors.append(f"Missing required npz keys: {missing}")
        return {"passed": False, "errors": errors, "warnings": warnings, "stats": {}}

    T = int(data["time_s"].shape[0])
    E = int(data["valid"].shape[1])
    if T < 2:
        errors.append(f"Too few substeps captured: T={T}")

    # 1. Check finiteness on all valid samples
    valid = data["valid"].astype(bool)  # (T, E)
    for k in REQUIRED_KEYS:
        arr = data[k]
        if arr.shape[0] != T:
            errors.append(f"Key {k} time dim mismatch: {arr.shape[0]} != {T}")
            continue
        if np.issubdtype(arr.dtype, np.floating):
            if arr.ndim >= 2 and arr.shape[1] == E:
                if not np.all(np.isfinite(arr[valid])):
                    errors.append(f"Non-finite values in valid samples of {k}")
            else:
                if not np.all(np.isfinite(arr)):
                    errors.append(f"Non-finite values in {k}")

    # 2. Check monotonic time and substep alignment
    dt_s = data["dt_s"]
    physics_dt = float(meta.get("physics_dt_s", np.median(dt_s)))
    time_diffs = np.diff(data["time_s"])
    if len(time_diffs) > 0 and not np.allclose(time_diffs, physics_dt, rtol=1e-3, atol=1e-6):
        warnings.append(
            f"Non-uniform substep dt detected: min={time_diffs.min():.6f}, max={time_diffs.max():.6f}, expected={physics_dt:.6f}"
        )

    # 3. Check sensor update period vs physics_dt (detect downsampling)
    sensor_period = float(meta.get("sensor_update_period_s", 0.0))
    if sensor_period > physics_dt + 1e-9:
        warnings.append(
            f"Contact sensor update_period ({sensor_period}s) > physics_dt ({physics_dt}s): force downsampling risk"
        )

    # 4. Check auto-reset isolation: once valid becomes False for an env, it must stay False
    for e in range(E):
        v = valid[:, e]
        false_idx = np.where(~v)[0]
        if len(false_idx) > 0:
            first_false = int(false_idx[0])
            if np.any(v[first_false:]):
                errors.append(f"Env {e} valid mask became True again after termination/reset at substep {first_false}")

    # 5. Check quaternion unit norm (IsaacLab wxyz)
    for qk in ("root_quat_wxyz", "foot_quat_wxyz"):
        q = data[qk][valid]
        if len(q) > 0:
            qn = np.linalg.norm(q, axis=-1)
            max_q_err = float(np.max(np.abs(qn - 1.0)))
            if max_q_err > 1e-3:
                errors.append(f"{qk} deviates from unit norm by {max_q_err:.4e}")

    # 6. Newton second law vertical check:
    #    Primary residual uses backward difference matching PhysX semi-implicit impulse:
    #        r_bwd[t] = F_tot_z[t] - M[t] * (g + (v_com_z[t] - v_com_z[t-1]) / dt)
    #    Central difference residual is also reported separately for reference.
    g = abs(float(meta.get("gravity_mps2", [0.0, 0.0, -9.81])[2]))
    f_feet_z = data["foot_forces_w"][:, :, :, 2]       # (T, E, 2)
    f_other_z = data["other_net_force_w"][:, :, 2]     # (T, E)
    f_tot_z = np.sum(f_feet_z, axis=-1) + f_other_z    # (T, E)
    mass = data["total_mass_kg"]                       # (T, E)
    com_vel_z = data["com_vel_w"][:, :, 2]             # (T, E)

    mg_ref = float(np.median(mass[valid]) * g) if np.any(valid) else 316.0
    rms_bwd = p95_bwd = float("nan")
    if T >= 2:
        pair_valid = valid[:-1] & valid[1:]
        a_bwd_z = (com_vel_z[1:] - com_vel_z[:-1]) / physics_dt
        r_bwd_z = f_tot_z[1:] - mass[1:] * (g + a_bwd_z)
        if np.any(pair_valid):
            res_vals = np.abs(r_bwd_z[pair_valid])
            rms_bwd = float(np.sqrt(np.mean(r_bwd_z[pair_valid] ** 2)))
            p95_bwd = float(np.percentile(res_vals, 95))
            if rms_bwd > newton_residual_warn_ratio * mg_ref:
                warnings.append(
                    f"Vertical Newton backward-diff residual RMS={rms_bwd:.2f} N exceeds "
                    f"{newton_residual_warn_ratio:.0%} of mg={mg_ref:.2f} N"
                )

    rms_central = float("nan")
    if T >= 3:
        interior = valid[:-2] & valid[1:-1] & valid[2:]
        a_central_z = (com_vel_z[2:] - com_vel_z[:-2]) / (2.0 * physics_dt)
        r_central_z = f_tot_z[1:-1] - mass[1:-1] * (g + a_central_z)
        if np.any(interior):
            rms_central = float(np.sqrt(np.mean(r_central_z[interior] ** 2)))

    # 7. Summary stats
    valid_fz_L = f_feet_z[:, :, 0][valid]
    valid_fz_R = f_feet_z[:, :, 1][valid]
    other_max = float(np.max(data["other_force_max_norm"][valid])) if np.any(valid) else 0.0
    stats = {
        "num_substeps": T,
        "num_envs": E,
        "valid_substeps_per_env": [int(valid[:, e].sum()) for e in range(E)],
        "total_mass_kg": round(float(np.median(mass[valid])), 5) if np.any(valid) else 0.0,
        "mg_N": round(mg_ref, 3),
        "left_Fz_max_N": round(float(np.max(valid_fz_L)), 3) if len(valid_fz_L) else 0.0,
        "right_Fz_max_N": round(float(np.max(valid_fz_R)), 3) if len(valid_fz_R) else 0.0,
        "other_body_force_max_N": round(other_max, 3),
        "newton_z_bwd_residual_rms_N": round(rms_bwd, 6) if np.isfinite(rms_bwd) else None,
        "newton_z_bwd_residual_p95_N": round(p95_bwd, 6) if np.isfinite(p95_bwd) else None,
        "newton_z_bwd_over_mg": round(rms_bwd / mg_ref, 6) if np.isfinite(rms_bwd) and mg_ref > 0 else None,
        "newton_z_central_residual_rms_N": round(rms_central, 6) if np.isfinite(rms_central) else None,
    }
    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz_path", type=Path)
    parser.add_argument("meta_path", type=Path)
    args = parser.parse_args()
    report = validate_dataset(args.npz_path, args.meta_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
