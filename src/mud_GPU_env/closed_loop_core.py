"""M3 Stage 2 core utilities: contact proxy, foot center sinkage, first-episode metrics, and rigid-vs-mud comparator.

Pure PyTorch / NumPy (no Isaac Sim dependency) so all logic is unit-testable locally on CPU.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from .batched_foot import quat_wxyz_to_rotmat
from .contact_diagnostics import MudContactTimeTracker
from .params import G1SoleGeometry

FOOT_BODY_NAMES: Tuple[str, str] = ("left_ankle_roll_link", "right_ankle_roll_link")
ANKLE_PITCH_BODY_NAMES: Tuple[str, str] = ("left_ankle_pitch_link", "right_ankle_pitch_link")
ANKLE_FOOT_BODY_NAMES: Tuple[str, ...] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_ankle_pitch_link",
    "right_ankle_pitch_link",
)

REQUIRED_RUN_JSON_KEYS: Tuple[str, ...] = (
    "ok",
    "ground_mode",
    "checkpoint_sha256",
    "actual_physics_dt_s",
    "step_dt_s",
    "seed",
    "speed_cmd_mps",
    "duration_s",
    "num_envs",
    "decimation",
    "metrics",
)
REQUIRED_CTRL_NPZ_KEYS: Tuple[str, ...] = (
    "time_s",
    "first_episode_valid",
    "obs_policy",
    "obs_history",
    "action",
    "command",
    "init_root_pos_w",
    "init_root_quat_wxyz",
    "init_joint_pos",
    "init_joint_vel",
)
REQUIRED_SUB_NPZ_KEYS: Tuple[str, ...] = (
    "time_s",
    "dt_s",
    "first_episode_valid",
    "post_fall_tail",
    "post_fall_after_auto_reset",
    "root_pos_w",
    "root_lin_vel_b",
    "foot_center_sinkage_m",
    "foot_max_sinkage_m",
    "foot_negative_impulse_step_Ns",
    "foot_force_w",
    "foot_torque_w",
    "foot_slip_speed_mps",
    "foot_submerged",
    "foot_positive_support",
    "foot_suction_only",
)


def partition_m3_fall_body_indices(
    body_names: Sequence[str],
    include_ankle_pitch_in_nonfoot_fall: bool = False,
) -> Dict[str, Any]:
    """Partition robot bodies into foot, ankle-pitch, excluded, and non-foot sets for M3 only."""
    name_list = list(body_names)
    foot_ids = [name_list.index(n) for n in FOOT_BODY_NAMES]
    ankle_pitch_ids = [name_list.index(n) for n in ANKLE_PITCH_BODY_NAMES if n in name_list]
    if include_ankle_pitch_in_nonfoot_fall:
        excluded_names = list(FOOT_BODY_NAMES)
        excluded_ids = list(foot_ids)
    else:
        excluded_names = [n for n in ANKLE_FOOT_BODY_NAMES if n in name_list]
        excluded_ids = [name_list.index(n) for n in excluded_names]
    non_foot_ids = [i for i in range(len(name_list)) if i not in excluded_ids]
    return {
        "foot_body_ids": foot_ids,
        "ankle_pitch_body_ids": ankle_pitch_ids,
        "ankle_pitch_body_names": [name_list[i] for i in ankle_pitch_ids],
        "excluded_body_ids": excluded_ids,
        "excluded_body_names": excluded_names,
        "non_foot_body_ids": non_foot_ids,
        "non_foot_body_names": [name_list[i] for i in non_foot_ids],
    }

# Explicit documentation of what MudContactSensorProxy & mud reward override cover vs preserve
M3_CONTACT_MAPPING_SPEC: Dict[str, Any] = {
    "mapped_from_mud_contact_tracker": [
        "data.current_contact_time[:, foot_sensor_ids] <- MudContactTimeTracker.current_contact_time (positive_support)",
        "data.last_contact_time[:, foot_sensor_ids] <- MudContactTimeTracker.last_contact_time",
        "data.current_air_time[:, foot_sensor_ids] <- MudContactTimeTracker.current_air_time",
        "data.last_air_time[:, foot_sensor_ids] <- MudContactTimeTracker.last_air_time",
        "compute_first_contact(dt)[:, foot_sensor_ids] <- MudContactTimeTracker.compute_first_contact(dt)",
        "cfg.rewards.feet_slide (when present in mud mode) <- replaced with positive-support mud feet_slide term without altering ContactSensor.net_forces_w_history",
    ],
    "preserved_from_legacy_contact_sensor": [
        "All non-foot body indices across current_contact_time, last_contact_time, current_air_time, last_air_time, compute_first_contact (self-collision preserved)",
        "data.net_forces_w and data.net_forces_w_history (unmodified raw PhysX sensor readings, also logged as orig_sensor_foot_force_w in substeps.npz)",
        "body_names, cfg, and all other sensor attributes delegated transparently",
    ],
    "unused_or_not_overridden": [
        "Rigid ground plane is removed at creation time (cfg.scene.terrain = None) in mud mode; virtual mud support does not populate PhysX net_forces_w.",
        "Non-foot fall detection against the virtual mud surface is evaluated separately via NonFootFallDetector (not injected into net_forces_w).",
    ],
}


class _MappedSensorDataView:
    """Proxy for `ContactSensor.data` overriding ONLY foot_sensor_ids timing columns."""

    def __init__(self, orig_data: Any, tracker: MudContactTimeTracker, foot_sensor_ids: Sequence[int]):
        self._orig = orig_data
        self._tracker = tracker
        self._foot_sids = list(int(i) for i in foot_sensor_ids)

    def _overlay(self, base: Tensor, foot_vals: Tensor) -> Tensor:
        out = base.clone()
        out[:, self._foot_sids] = foot_vals.to(device=base.device, dtype=base.dtype)
        return out

    @property
    def current_contact_time(self) -> Tensor:
        return self._overlay(self._orig.current_contact_time, self._tracker.current_contact_time)

    @property
    def last_contact_time(self) -> Tensor:
        return self._overlay(self._orig.last_contact_time, self._tracker.last_contact_time)

    @property
    def current_air_time(self) -> Tensor:
        return self._overlay(self._orig.current_air_time, self._tracker.current_air_time)

    @property
    def last_air_time(self) -> Tensor:
        return self._overlay(self._orig.last_air_time, self._tracker.last_air_time)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


class MudContactSensorProxy:
    """Wraps legacy Isaac Lab `ContactSensor` for mud closed-loop replay without modifying old code.

    Preserves all non-foot self-collision channels and delegates all non-timing attributes,
    while mapping 2-column `MudContactTimeTracker` (`[left, right]`) onto `foot_sensor_ids`.
    """

    def __init__(self, orig_sensor: Any, tracker: MudContactTimeTracker, foot_sensor_ids: Sequence[int]):
        if len(foot_sensor_ids) != 2:
            raise ValueError(f"Expected 2 foot_sensor_ids, got {foot_sensor_ids}")
        self._orig = orig_sensor
        self._tracker = tracker
        self._foot_sids = list(int(i) for i in foot_sensor_ids)
        self._data_view = _MappedSensorDataView(orig_sensor.data, tracker, self._foot_sids)

    @property
    def data(self) -> _MappedSensorDataView:
        return self._data_view

    def compute_first_contact(self, dt: float, abs_tol: float = 1.0e-8) -> Tensor:
        base = self._orig.compute_first_contact(dt, abs_tol=abs_tol)
        out = base.clone()
        out[:, self._foot_sids] = self._tracker.compute_first_contact(dt).to(device=base.device, dtype=base.dtype)
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


def compute_mud_feet_slide_penalty(
    foot_lin_vel_w: Tensor,
    positive_support: Tensor,
) -> Tensor:
    """Positive-support foot sliding penalty matching Isaac Lab feet_slide semantics without net_forces_w_history."""
    vel_xy_norm = torch.linalg.norm(foot_lin_vel_w[..., :2], dim=-1)  # (E, 2)
    return torch.sum(vel_xy_norm * positive_support.to(dtype=vel_xy_norm.dtype), dim=-1)


def compute_foot_center_sinkage(
    foot_link_pos_rel: Tensor,
    foot_link_quat_wxyz: Tensor,
    sole: G1SoleGeometry = G1SoleGeometry(),
    mud_surface_z: float = 0.0,
) -> Tensor:
    """Compute geometric sole-center sinkage [m] (downward positive, clamped >= 0), shape (E, 2)."""
    cx = 0.5 * (sole.x_min + sole.x_max)
    center_local = torch.tensor(
        [cx, 0.0, sole.z_sole],
        dtype=foot_link_pos_rel.dtype,
        device=foot_link_pos_rel.device,
    )
    R = quat_wxyz_to_rotmat(foot_link_quat_wxyz)  # (E, 2, 3, 3)
    center_rel = foot_link_pos_rel + torch.einsum("efij,j->efi", R, center_local)
    return torch.clamp_min(float(mud_surface_z) - center_rel[..., 2], 0.0)


def compute_initial_heading_lateral_drift(
    root_xy: np.ndarray,
    initial_xy: np.ndarray,
    initial_quat_wxyz: np.ndarray,
) -> np.ndarray:
    """Project world XY displacement onto each env's initial heading lateral axis (body +Y from initial yaw)."""
    q = np.asarray(initial_quat_wxyz, dtype=np.float64)  # (E, 4) wxyz
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw0 = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))  # (E,)
    dx = root_xy[:, :, 0] - initial_xy[None, :, 0]  # (T, E)
    dy = root_xy[:, :, 1] - initial_xy[None, :, 1]  # (T, E)
    return -np.sin(yaw0)[None, :] * dx + np.cos(yaw0)[None, :] * dy


def compute_episode_metrics(
    substeps: Dict[str, np.ndarray],
    control_steps: Dict[str, np.ndarray],
    speed_cmd_mps: float,
    initial_xy: np.ndarray,
    fall_info: Dict[str, Any],
    ground_mode: str = "mud",
    expected_full_substeps: Optional[int] = None,
    initial_quat_wxyz: Optional[np.ndarray] = None,
    robot_body_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute first-episode metrics strictly over `first_episode_valid` samples (excluding reset/post-fall tail)."""
    valid_sub = np.asarray(substeps["first_episode_valid"], dtype=bool)  # (T_sub, E)
    valid_ctrl = np.asarray(control_steps["first_episode_valid"], dtype=bool)  # (T_ctrl, E)
    dt_s = float(np.median(substeps["dt_s"]))
    E = int(valid_sub.shape[1])

    # Check finiteness across all recorded valid substeps & control steps
    finite_ok = True
    nonfinite_fields: List[str] = []
    for k, arr in substeps.items():
        if np.issubdtype(arr.dtype, np.floating):
            sel = arr[valid_sub] if (arr.ndim >= 2 and arr.shape[:2] == valid_sub.shape) else arr
            if sel.size > 0 and not np.all(np.isfinite(sel)):
                finite_ok = False
                nonfinite_fields.append(f"substeps.{k}")
    for k, arr in control_steps.items():
        if np.issubdtype(arr.dtype, np.floating):
            sel = arr[valid_ctrl] if (arr.ndim >= 2 and arr.shape[:2] == valid_ctrl.shape) else arr
            if sel.size > 0 and not np.all(np.isfinite(sel)):
                finite_ok = False
                nonfinite_fields.append(f"control_steps.{k}")

    if not np.any(valid_sub):
        return {
            "finite": finite_ok,
            "nonfinite_fields": nonfinite_fields,
            "valid_substeps_total": 0,
            "error": "No valid first-episode substeps recorded",
        }

    # Check actual velocity command match on valid control steps
    cmd_match_ok = True
    cmd_max_err = 0.0
    if "command" in control_steps and np.any(valid_ctrl):
        cmd_vx = np.asarray(control_steps["command"][:, :, 0], dtype=np.float64)[valid_ctrl]
        cmd_max_err = float(np.max(np.abs(cmd_vx - float(speed_cmd_mps))))
        cmd_match_ok = cmd_max_err <= 1e-4

    # Check full substep count for non-fallen envs
    per_env_valid_steps = [int(valid_sub[:, e].sum()) for e in range(E)]
    fallen_mask = np.asarray(fall_info.get("fallen_mask", [False] * E), dtype=bool)
    full_steps_ok = True
    if expected_full_substeps is not None:
        for e in range(E):
            if (not fallen_mask[e]) and (per_env_valid_steps[e] != int(expected_full_substeps)):
                full_steps_ok = False

    vx_b = np.asarray(substeps["root_lin_vel_b"][:, :, 0], dtype=np.float64)
    vy_b = np.asarray(substeps["root_lin_vel_b"][:, :, 1], dtype=np.float64)
    root_xy = np.asarray(substeps["root_pos_w"][:, :, :2], dtype=np.float64)
    vx_rmse = float(np.sqrt(np.mean((vx_b[valid_sub] - float(speed_cmd_mps)) ** 2)))
    mean_abs_vy = float(np.mean(np.abs(vy_b[valid_sub])))

    q0 = initial_quat_wxyz if initial_quat_wxyz is not None else control_steps.get("init_root_quat_wxyz")
    if q0 is None:
        q0 = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64), (E, 1))
    lat_disp = np.abs(compute_initial_heading_lateral_drift(root_xy, initial_xy, q0))
    max_lat_drift = float(np.max(lat_disp[valid_sub]))

    center_sink = np.asarray(substeps["foot_center_sinkage_m"], dtype=np.float64)  # (T, E, 2)
    max_sink = np.asarray(substeps["foot_max_sinkage_m"], dtype=np.float64)        # (T, E, 2)
    neg_imp_step = np.asarray(substeps["foot_negative_impulse_step_Ns"], dtype=np.float64)
    slip = np.asarray(substeps["foot_slip_speed_mps"], dtype=np.float64)
    subm = np.asarray(substeps["foot_submerged"], dtype=bool)
    pos_sup = np.asarray(substeps["foot_positive_support"], dtype=bool)
    suc_only = np.asarray(substeps["foot_suction_only"], dtype=bool)

    valid_foot_2 = np.broadcast_to(valid_sub[:, :, None], center_sink.shape)
    # Foot slip is strictly measured under positive support (matching S2R1)
    slip_support_mask = valid_foot_2 & pos_sup

    torque_measured = ground_mode == "mud"
    max_torque_nm: Optional[float] = None
    if torque_measured:
        tau_norm = np.linalg.norm(np.asarray(substeps["foot_torque_w"], dtype=np.float64), axis=-1)
        max_torque_nm = round(float(np.max(tau_norm[valid_foot_2])), 4)

    orig_sensor_max_n: Optional[float] = None
    if "orig_sensor_foot_force_w" in substeps:
        orig_norm = np.linalg.norm(np.asarray(substeps["orig_sensor_foot_force_w"], dtype=np.float64), axis=-1)
        orig_sensor_max_n = round(float(np.max(orig_norm[valid_foot_2])), 4)

    ankle_warn_substeps: Optional[int] = None
    ankle_min_z_mm: Optional[float] = None
    if "ankle_pitch_below_mud_warn" in substeps:
        ap_warn = np.asarray(substeps["ankle_pitch_below_mud_warn"], dtype=bool)
        ankle_warn_substeps = int(np.sum(ap_warn[valid_sub]))
    if "ankle_pitch_min_z_m" in substeps:
        ap_z = np.asarray(substeps["ankle_pitch_min_z_m"], dtype=np.float64)
        ankle_min_z_mm = round(float(np.min(ap_z[valid_sub])) * 1000.0, 4)

    min_nf_z_mm: Optional[float] = None
    min_nf_body_name: Optional[str] = None
    if "min_non_foot_z_m" in substeps:
        nf_z = np.asarray(substeps["min_non_foot_z_m"], dtype=np.float64)
        valid_nf_vals = nf_z[valid_sub]
        min_pos = int(np.argmin(valid_nf_vals))
        min_nf_z_mm = round(float(valid_nf_vals[min_pos]) * 1000.0, 4)
        if "min_non_foot_body_idx" in substeps and robot_body_names is not None:
            nf_idx_valid = np.asarray(substeps["min_non_foot_body_idx"], dtype=np.int64)[valid_sub]
            b_idx = int(nf_idx_valid[min_pos])
            if 0 <= b_idx < len(robot_body_names):
                min_nf_body_name = str(robot_body_names[b_idx])

    fallen_envs = int(fall_info.get("fallen_envs", 0))
    completed_envs = E - fallen_envs

    out: Dict[str, Any] = {
        "finite": finite_ok,
        "nonfinite_fields": nonfinite_fields,
        "command_match_ok": cmd_match_ok,
        "command_vx_max_err_mps": round(cmd_max_err, 6),
        "full_steps_ok": full_steps_ok,
        "expected_full_substeps": expected_full_substeps,
        "num_envs": E,
        "completed_envs": completed_envs,
        "fallen_envs": fallen_envs,
        "completion_rate": round(completed_envs / max(E, 1), 6),
        "fall_times_s": fall_info.get("fall_times_s", []),
        "fall_reasons": fall_info.get("fall_reasons", []),
        "valid_substeps_per_env": per_env_valid_steps,
        "valid_duration_per_env_s": [round(s * dt_s, 6) for s in per_env_valid_steps],
        "post_fall_tail_substeps_total": int(np.asarray(substeps["post_fall_tail"], dtype=bool).sum()),
        "post_fall_after_auto_reset_substeps": int(
            np.asarray(substeps.get("post_fall_after_auto_reset", np.zeros_like(valid_sub)), dtype=bool).sum()
        ),
        "vx_rmse_body_mps": round(vx_rmse, 6),
        "mean_abs_vy_body_mps": round(mean_abs_vy, 6),
        "max_lateral_drift_m": round(max_lat_drift, 6),
        "max_center_sinkage_mm": round(float(np.max(center_sink[valid_foot_2])) * 1000.0, 4),
        "max_deepest_patch_sinkage_mm": round(float(np.max(max_sink[valid_foot_2])) * 1000.0, 4),
        "total_negative_impulse_Ns": round(float(np.sum(neg_imp_step[valid_foot_2])), 6),
        "foot_torque_measured": torque_measured,
        "max_foot_torque_norm_Nm": max_torque_nm,
        "orig_sensor_foot_force_max_norm_N": orig_sensor_max_n,
        "mean_positive_support_slip_mps": round(float(np.mean(slip[slip_support_mask])), 6) if np.any(slip_support_mask) else 0.0,
        "max_positive_support_slip_mps": round(float(np.max(slip[slip_support_mask])), 6) if np.any(slip_support_mask) else 0.0,
        "submerged_fraction": round(float(np.mean(subm[valid_foot_2])), 6),
        "positive_support_fraction": round(float(np.mean(pos_sup[valid_foot_2])), 6),
        "suction_only_fraction": round(float(np.mean(suc_only[valid_foot_2])), 6),
    }
    if ankle_warn_substeps is not None:
        out["ankle_pitch_warning_substeps"] = ankle_warn_substeps
    if ankle_min_z_mm is not None:
        out["ankle_pitch_min_z_mm"] = ankle_min_z_mm
    if min_nf_z_mm is not None:
        out["min_non_foot_z_mm"] = min_nf_z_mm
    if min_nf_body_name is not None:
        out["min_non_foot_body_name"] = min_nf_body_name
    return out


def _compute_window_subset_metrics(
    substeps: Dict[str, np.ndarray],
    valid_mask: np.ndarray,
    initial_xy: np.ndarray,
    initial_quat_wxyz: np.ndarray,
    speed_cmd_mps: float,
) -> Dict[str, Any]:
    """Compute RMSE, initial-heading lateral drift, and positive-support slip on an arbitrary (T, E) mask."""
    T = valid_mask.shape[0]
    if not np.any(valid_mask):
        return {
            "valid_substeps_total": 0,
            "vx_rmse_body_mps": None,
            "max_lateral_drift_m": None,
            "mean_positive_support_slip_mps": None,
            "max_positive_support_slip_mps": None,
        }
    vx_b = np.asarray(substeps["root_lin_vel_b"][:T, :, 0], dtype=np.float64)
    root_xy = np.asarray(substeps["root_pos_w"][:T, :, :2], dtype=np.float64)
    slip = np.asarray(substeps["foot_slip_speed_mps"][:T], dtype=np.float64)
    pos_sup = np.asarray(substeps["foot_positive_support"][:T], dtype=bool)
    lat_disp = np.abs(compute_initial_heading_lateral_drift(root_xy, initial_xy, initial_quat_wxyz))
    valid_foot = np.broadcast_to(valid_mask[:, :, None], slip.shape)
    slip_mask = valid_foot & pos_sup
    return {
        "valid_substeps_total": int(valid_mask.sum()),
        "vx_rmse_body_mps": round(float(np.sqrt(np.mean((vx_b[valid_mask] - float(speed_cmd_mps)) ** 2))), 6),
        "max_lateral_drift_m": round(float(np.max(lat_disp[valid_mask])), 6),
        "mean_positive_support_slip_mps": round(float(np.mean(slip[slip_mask])), 6) if np.any(slip_mask) else 0.0,
        "max_positive_support_slip_mps": round(float(np.max(slip[slip_mask])), 6) if np.any(slip_mask) else 0.0,
    }


def _validate_single_run(run_dir: Path, expected_mode: str) -> Dict[str, Any]:
    """Strictly validate a single rigid or mud output directory (supporting S2R2+ outputs)."""
    errors: List[str] = []
    json_path = run_dir / f"eval_{expected_mode}.json"
    ctrl_path = run_dir / "control_steps.npz"
    sub_path = run_dir / "substeps.npz"

    if not json_path.is_file():
        errors.append(f"missing {json_path.name}")
    if not ctrl_path.is_file():
        errors.append(f"missing {ctrl_path.name}")
    if not sub_path.is_file():
        errors.append(f"missing {sub_path.name}")
    if errors:
        return {"ok": False, "errors": errors}

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(ctrl_path) as f_ctrl:
        ctrl = {k: f_ctrl[k] for k in f_ctrl.files}
    with np.load(sub_path) as f_sub:
        sub = {k: f_sub[k] for k in f_sub.files}

    missing_json = [k for k in REQUIRED_RUN_JSON_KEYS if k not in meta or meta[k] is None]
    missing_ctrl = [k for k in REQUIRED_CTRL_NPZ_KEYS if k not in ctrl]
    missing_sub = [k for k in REQUIRED_SUB_NPZ_KEYS if k not in sub]
    if missing_json:
        errors.append(f"missing json keys: {missing_json}")
    if missing_ctrl:
        errors.append(f"missing control_steps.npz keys: {missing_ctrl}")
    if missing_sub:
        errors.append(f"missing substeps.npz keys: {missing_sub}")
    if errors:
        return {"ok": False, "errors": errors, "meta": meta}

    if meta.get("ok") is not True:
        errors.append(f"report ok={meta.get('ok')}")
    if meta.get("ground_mode") != expected_mode:
        errors.append(f"ground_mode={meta.get('ground_mode')} != {expected_mode}")

    valid_sub = np.asarray(sub["first_episode_valid"], dtype=bool)
    valid_ctrl = np.asarray(ctrl["first_episode_valid"], dtype=bool)
    post_tail = np.asarray(sub["post_fall_tail"], dtype=bool)
    post_reset = np.asarray(sub["post_fall_after_auto_reset"], dtype=bool)
    if valid_sub.ndim != 2 or valid_ctrl.ndim != 2:
        errors.append("first_episode_valid must be 2D (T, E)")
        return {"ok": False, "errors": errors, "meta": meta}

    E = int(meta["num_envs"])
    if valid_sub.shape[1] != E or valid_ctrl.shape[1] != E:
        errors.append(f"env count mismatch: json={E}, sub={valid_sub.shape[1]}, ctrl={valid_ctrl.shape[1]}")

    # Contiguous prefix & auto-reset isolation check
    prefix_ok = True
    for e in range(valid_sub.shape[1]):
        col = valid_sub[:, e]
        if col.size > 1 and np.any((~col[:-1]) & col[1:]):
            prefix_ok = False
    for e in range(valid_ctrl.shape[1]):
        col = valid_ctrl[:, e]
        if col.size > 1 and np.any((~col[:-1]) & col[1:]):
            prefix_ok = False
    auto_reset_isolated = (
        prefix_ok
        and (not np.any(valid_sub & post_tail))
        and (not np.any(valid_sub & post_reset))
        and (not np.any(post_reset))
    )
    if not auto_reset_isolated:
        errors.append("auto-reset or post-fall tail leaked into first_episode_valid")

    # Continuous time check
    dt_phys = float(meta["actual_physics_dt_s"])
    t_sub = np.asarray(sub["time_s"], dtype=np.float64)
    t_ctrl = np.asarray(ctrl["time_s"], dtype=np.float64)
    time_continuous = (
        t_sub.ndim == 1
        and t_sub.size > 0
        and abs(float(t_sub[0]) - dt_phys) <= 1e-5
        and (t_sub.size == 1 or float(np.max(np.abs(np.diff(t_sub) - dt_phys))) <= 1e-5)
        and t_ctrl.ndim == 1
        and t_ctrl.size > 0
        and (t_ctrl.size == 1 or bool(np.all(np.diff(t_ctrl) > 0.0)))
    )
    if not time_continuous:
        errors.append("substeps or control_steps time_s is not continuous/monotonic")

    # Finiteness check: rigid foot_torque_w NaN is the ONLY unmeasured exception
    nonfinite: List[str] = []
    for k, arr in sub.items():
        if expected_mode == "rigid" and k == "foot_torque_w":
            continue
        if np.issubdtype(arr.dtype, np.floating):
            sel = arr[valid_sub] if (arr.ndim >= 2 and arr.shape[:2] == valid_sub.shape) else arr
            if sel.size > 0 and not np.all(np.isfinite(sel)):
                nonfinite.append(f"substeps.{k}")
    for k, arr in ctrl.items():
        if np.issubdtype(arr.dtype, np.floating):
            sel = arr[valid_ctrl] if (arr.ndim >= 2 and arr.shape[:2] == valid_ctrl.shape) else arr
            if sel.size > 0 and not np.all(np.isfinite(sel)):
                nonfinite.append(f"control_steps.{k}")
    if nonfinite:
        errors.append(f"non-finite arrays: {nonfinite}")

    if expected_mode == "rigid":
        m_meta = meta.get("metrics", {})
        if m_meta.get("foot_torque_measured") is not False or m_meta.get("max_foot_torque_norm_Nm") is not None:
            errors.append("rigid report must mark foot_torque_measured=False and max_foot_torque_norm_Nm=None")

    # Actual 3D velocity command check on valid control steps
    cmd = np.asarray(ctrl["command"], dtype=np.float64)
    speed_cmd = float(meta["speed_cmd_mps"])
    if cmd.ndim != 3 or cmd.shape[2] < 3 or not np.any(valid_ctrl):
        errors.append("invalid 3D command array in control_steps.npz")
        cmd_3d_ok = False
    else:
        cmd_valid = cmd[valid_ctrl]
        err_vx = float(np.max(np.abs(cmd_valid[:, 0] - speed_cmd)))
        err_vy = float(np.max(np.abs(cmd_valid[:, 1])))
        err_wz = float(np.max(np.abs(cmd_valid[:, 2])))
        cmd_3d_ok = (err_vx <= 1e-4) and (err_vy <= 1e-4) and (err_wz <= 1e-4)
        if not cmd_3d_ok:
            errors.append(f"3D command mismatch: vx_err={err_vx:.6g}, vy_err={err_vy:.6g}, wz_err={err_wz:.6g}")

    # First-episode step count and exit condition check
    step_dt = float(meta["step_dt_s"])
    decimation = int(meta["decimation"])
    duration_s = float(meta["duration_s"])
    expected_full_substeps = int(round(duration_s / step_dt)) * decimation
    m_meta = meta.get("metrics", {})
    fallen_envs = int(m_meta.get("fallen_envs", 0))
    fall_times = list(m_meta.get("fall_times_s", []))
    fall_reasons = list(m_meta.get("fall_reasons", []))
    per_env_valid = [int(valid_sub[:, e].sum()) for e in range(valid_sub.shape[1])]
    steps_and_exit_ok = True
    fallen_count_inferred = 0
    for n_sub in per_env_valid:
        if n_sub <= 0 or n_sub > expected_full_substeps:
            steps_and_exit_ok = False
        elif n_sub < expected_full_substeps:
            fallen_count_inferred += 1
    if fallen_envs < fallen_count_inferred:
        steps_and_exit_ok = False
    if fallen_envs > 0 and (len(fall_times) < fallen_envs or len(fall_reasons) < fallen_envs):
        steps_and_exit_ok = False
    if not steps_and_exit_ok:
        errors.append(
            f"step count / exit condition inconsistent: per_env_valid={per_env_valid}, "
            f"expected_full={expected_full_substeps}, fallen_envs={fallen_envs}"
        )

    # Mud zero-floor check
    zero_floor_ok = True
    if expected_mode == "mud":
        if not (bool(meta.get("terrain_removed", False)) or int(meta.get("disabled_ground_colliders", 0)) >= 1):
            zero_floor_ok = False
            errors.append("mud run has neither terrain_removed=True nor disabled_ground_colliders>=1")
        if "orig_sensor_foot_force_w" in sub and np.any(valid_sub):
            vf2 = np.broadcast_to(valid_sub[:, :, None], sub["orig_sensor_foot_force_w"].shape[:3])
            max_orig = float(np.max(np.linalg.norm(np.asarray(sub["orig_sensor_foot_force_w"], dtype=np.float64), axis=-1)[vf2]))
            if max_orig > 1e-6:
                zero_floor_ok = False
                errors.append(f"mud orig_sensor_foot_force_w non-zero: {max_orig:.6g} N")

    # Recompute first-episode metrics with initial-heading lateral drift
    sub_for_metrics = dict(sub)
    if expected_mode == "rigid":
        sub_for_metrics.pop("foot_torque_w", None)
    init_xy = np.asarray(ctrl["init_root_pos_w"], dtype=np.float64)[:, :2]
    init_q = np.asarray(ctrl["init_root_quat_wxyz"], dtype=np.float64)
    fall_info = {
        "fallen_envs": fallen_envs,
        "fallen_mask": [n < expected_full_substeps for n in per_env_valid],
        "fall_times_s": fall_times,
        "fall_reasons": fall_reasons,
    }
    recomputed = compute_episode_metrics(
        sub_for_metrics,
        ctrl,
        speed_cmd,
        init_xy,
        fall_info,
        ground_mode=expected_mode,
        expected_full_substeps=expected_full_substeps,
        initial_quat_wxyz=init_q,
        robot_body_names=meta.get("robot_body_names"),
    )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "meta": meta,
        "ctrl": ctrl,
        "sub": sub,
        "checks": {
            "required_keys_present": True,
            "auto_reset_isolated": auto_reset_isolated,
            "time_continuous": time_continuous,
            "finite": len(nonfinite) == 0,
            "command_3d_ok": cmd_3d_ok,
            "steps_and_exit_ok": steps_and_exit_ok,
            "zero_floor_ok": zero_floor_ok,
        },
        "first_episode_metrics": recomputed,
    }


def compare_rigid_and_mud_runs(rigid_dir: Path, mud_dir: Path) -> Dict[str, Any]:
    """Strictly verify paired rigid vs mud runs (supporting S2R2+ outputs) and compute common-window metrics."""
    r_val = _validate_single_run(rigid_dir, "rigid")
    m_val = _validate_single_run(mud_dir, "mud")

    if ("ctrl" not in r_val) or ("ctrl" not in m_val):
        return {
            "ok": False,
            "rigid_dir": str(rigid_dir),
            "mud_dir": str(mud_dir),
            "rigid_errors": r_val.get("errors", []),
            "mud_errors": m_val.get("errors", []),
            "paired_checks": {"required_files_and_keys_present": False},
        }

    r_json, m_json = r_val["meta"], m_val["meta"]
    r_ctrl, m_ctrl = r_val["ctrl"], m_val["ctrl"]
    r_sub, m_sub = r_val["sub"], m_val["sub"]

    obs_diff = float(np.max(np.abs(np.asarray(r_ctrl["obs_policy"][0], dtype=np.float64) - np.asarray(m_ctrl["obs_policy"][0], dtype=np.float64))))
    hist_diff = float(np.max(np.abs(np.asarray(r_ctrl["obs_history"][0], dtype=np.float64) - np.asarray(m_ctrl["obs_history"][0], dtype=np.float64))))
    act_diff = float(np.max(np.abs(np.asarray(r_ctrl["action"][0], dtype=np.float64) - np.asarray(m_ctrl["action"][0], dtype=np.float64))))

    init_state_diffs: Dict[str, float] = {}
    for k in ("init_root_pos_w", "init_root_quat_wxyz", "init_joint_pos", "init_joint_vel"):
        init_state_diffs[k] = float(np.max(np.abs(np.asarray(r_ctrl[k], dtype=np.float64) - np.asarray(m_ctrl[k], dtype=np.float64))))

    r_vc = np.asarray(r_ctrl["first_episode_valid"], dtype=bool)
    m_vc = np.asarray(m_ctrl["first_episode_valid"], dtype=bool)
    tc_min = min(r_vc.shape[0], m_vc.shape[0])
    common_vc = r_vc[:tc_min] & m_vc[:tc_min]
    if np.any(common_vc):
        cmd_diff = float(np.max(np.abs(
            np.asarray(r_ctrl["command"][:tc_min], dtype=np.float64)[common_vc]
            - np.asarray(m_ctrl["command"][:tc_min], dtype=np.float64)[common_vc]
        )))
    else:
        cmd_diff = float("inf")

    init_state_identical = all(v <= 1e-5 for v in init_state_diffs.values())
    first_step_identical = (obs_diff <= 1e-5) and (hist_diff <= 1e-5) and (act_diff <= 1e-5) and init_state_identical

    paired_checks = {
        "required_files_and_keys_present": True,
        "checkpoint_sha256_match": r_json.get("checkpoint_sha256") == m_json.get("checkpoint_sha256"),
        "physics_dt_match": abs(float(r_json["actual_physics_dt_s"]) - float(m_json["actual_physics_dt_s"])) < 1e-9,
        "control_dt_match": abs(float(r_json["step_dt_s"]) - float(m_json["step_dt_s"])) < 1e-9,
        "seed_match": r_json.get("seed") == m_json.get("seed"),
        "num_envs_match": r_json.get("num_envs") == m_json.get("num_envs"),
        "speed_cmd_match": r_json.get("speed_cmd_mps") == m_json.get("speed_cmd_mps"),
        "duration_match": r_json.get("duration_s") == m_json.get("duration_s"),
        "command_3d_max_abs_diff": cmd_diff,
        "command_3d_match": cmd_diff <= 1e-5,
        "first_obs_max_abs_diff": obs_diff,
        "first_obs_history_max_abs_diff": hist_diff,
        "first_action_max_abs_diff": act_diff,
        "init_state_max_abs_diffs": init_state_diffs,
        "first_step_identical": first_step_identical,
    }

    r_vs = np.asarray(r_sub["first_episode_valid"], dtype=bool)
    m_vs = np.asarray(m_sub["first_episode_valid"], dtype=bool)
    ts_min = min(r_vs.shape[0], m_vs.shape[0])
    common_vs = r_vs[:ts_min] & m_vs[:ts_min]
    dt_s = float(r_json["actual_physics_dt_s"])
    speed_cmd = float(r_json["speed_cmd_mps"])
    r_init_xy = np.asarray(r_ctrl["init_root_pos_w"], dtype=np.float64)[:, :2]
    r_init_q = np.asarray(r_ctrl["init_root_quat_wxyz"], dtype=np.float64)
    m_init_xy = np.asarray(m_ctrl["init_root_pos_w"], dtype=np.float64)[:, :2]
    m_init_q = np.asarray(m_ctrl["init_root_quat_wxyz"], dtype=np.float64)

    common_per_env = [int(common_vs[:, e].sum()) for e in range(common_vs.shape[1])]
    common_window = {
        "common_valid_substeps_per_env": common_per_env,
        "common_valid_duration_per_env_s": [round(n * dt_s, 6) for n in common_per_env],
        "rigid": _compute_window_subset_metrics(r_sub, common_vs, r_init_xy, r_init_q, speed_cmd),
        "mud": _compute_window_subset_metrics(m_sub, common_vs, m_init_xy, m_init_q, speed_cmd),
    }

    ok = bool(
        r_val["ok"]
        and m_val["ok"]
        and paired_checks["checkpoint_sha256_match"]
        and paired_checks["physics_dt_match"]
        and paired_checks["control_dt_match"]
        and paired_checks["seed_match"]
        and paired_checks["num_envs_match"]
        and paired_checks["speed_cmd_match"]
        and paired_checks["duration_match"]
        and paired_checks["command_3d_match"]
        and paired_checks["first_step_identical"]
    )
    return {
        "ok": ok,
        "rigid_dir": str(rigid_dir),
        "mud_dir": str(mud_dir),
        "rigid_checks": r_val["checks"],
        "mud_checks": m_val["checks"],
        "rigid_errors": r_val["errors"],
        "mud_errors": m_val["errors"],
        "paired_checks": paired_checks,
        "common_valid_window": common_window,
        "rigid_first_episode_metrics": r_val["first_episode_metrics"],
        "mud_first_episode_metrics": m_val["first_episode_metrics"],
        "rigid_metrics": r_json.get("metrics", {}),
        "mud_metrics": m_json.get("metrics", {}),
        "mud_terrain_removed": m_json.get("terrain_removed"),
        "mud_disabled_ground_colliders": m_json.get("disabled_ground_colliders"),
        "contact_mapping_spec": M3_CONTACT_MAPPING_SPEC,
    }
