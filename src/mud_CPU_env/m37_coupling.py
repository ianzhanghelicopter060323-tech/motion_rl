"""M3.7 MuJoCo multi-step whole-body semi-implicit mud coupling engine (EX, EQ06, WB, NOMUD).

Coupling formulation for WB (Whole-Body Semi-Implicit, W25 raw D4-A, CPU float64):
  1. At frozen step-start configuration (q_k, v_k) with active control targets & gains:
     - Advance D4-A channels ONCE on step-start patch kinematics (d1, u1) -> (sigma_b, q, sig_s, in_mud).
     - Exact normal force decomposition (verified against EX to < 1e-12 N):
           f_n_nonvisc_i = dA * (sigma_b_i + q_i + sig_s_i)   if in_mud_i else 0
           c_i           = dA * eta_inf / Lc                  if in_mud_i else 0
           f_n_visc_EX_i = -c_i * (J_z @ v_k)_i               (world +z upward positive)
     - Extract (43x43 M, 16x43 J_z) at (q_k, v_k) and exact implicitfast diagonal damping
           D_imp = diag(model.dof_damping) + diag(act_kd_by_dof)
           A_pd_extra = h * D_imp,   M_eff = M + A_pd_extra.
     - Predictor-corrector on an ISOLATED MuJoCo clone `data_pred` (NEVER touching real `data`
       or D4-A channel history):
         * Apply f_n_nonvisc + f_tan_est (+ any external pelvis load) to `data_pred.xfrc_applied`.
         * Step `data_pred` ONCE via `mj_step(model, data_pred)` -> `v_free = data_pred.qvel`.
         * Equivalent generalized non-viscous force for M3.6 solver:
               Q_other = (M_eff @ v_free - M @ v_k) / h
           which encodes gravity, Coriolis/bias, passive forces, explicit PD, actuator limits,
           non-viscous mud forces, and tangential forces without double-counting implicit PD!
         * Solve coupled SPD system via M3.6 `solve_whole_body_viscous_step`:
               (M + A_pd_extra + h J_z^T C J_z) v_pred = M v_k + h Q_other = M_eff v_free
               f_n_visc_wb = -c * (J_z @ v_pred)
         * Recompute tangential engineering force `f_tan_wb` using corrected normal force
           `f_n_wb = f_n_nonvisc + f_n_visc_wb` (matching `batched_foot.py` verbatim).
         * Repeat up to `max_pc_iters` (default 3) until `||f_tan_wb - f_tan_prev||_inf < 1e-4 N`.
     - Apply final `(f_n_wb, f_tan_wb)` about true body COM `xipos` to real `data.xfrc_applied`
       ONCE, and advance real `data` ONCE via `mj_step(model, data)` -> `v_actual = data.qvel`.
     - NEVER overwrite real `data.qvel` with `v_pred`; record `v_pred` vs `v_actual` mismatch
       and `f_n_visc_wb` vs `-c * (J_z @ v_actual)` at every substep!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch

from mud_GPU_env.batched_d4a import BatchedScalarMudChannel
from mud_GPU_env.batched_foot import quat_wxyz_to_rotmat
from mud_GPU_env.params import BatchedMudFootConfig, G1SoleGeometry, TABLE_S1_VERTICAL, UnresolvedAssumptions
from mud_CPU_env.exp_d_mujoco import (
    CONTROL_DT_S,
    DEFAULT_CKPT_PATH,
    DEFAULT_M3_CONTROL_NPZ,
    DEFAULT_META_PATH,
    DEFAULT_XML_PATH,
    StandaloneDualActor,
    _apply_g1_action_to_mujoco,
    _geom_endpoint_decomp_mm,
    _quat_wxyz_to_rotmat,
    _read_foot_state_world,
    _reset_to_m3_init,
    _smoothstep,
)
from mud_CPU_env.m36_mujoco_extract import build_sole_local_points, extract_g1_linearization
from mud_CPU_env.m36_solver import solve_whole_body_viscous_step
from mud_CPU_env.metrics import sanitize_json_value

M37_DT_MS_ALL: Tuple[float, ...] = (
    5.0,
    2.5,
    1.25,
    0.625,
    0.3125,
    0.15625,
    0.078125,
    0.0390625,
)


@dataclass(frozen=True)
class M37SimConfig:
    case_id: str
    method: str  # "NOMUD", "EX", "EQ06", "WB"
    dt_ms: float
    duration_s: float
    control_mode: str = "fixed_actions"  # "fixed_actions", "closed_loop", "default_pd", "custom_targets"
    tangential_enabled: bool = True
    wb_freeze_tangential: bool = False
    wb_max_pc_iters: int = 10
    wb_pc_tol_N: float = 1e-4
    mud_surface_z: float = 0.0
    fall_pelvis_z_m: Optional[float] = None  # Only set for extended policy replay (H2)
    blowup_pos_m: float = 5.0
    blowup_vel: float = 1e4


@dataclass
class M37RunSummary:
    case_id: str
    method: str
    dt_ms: float
    dt_s: float
    duration_s: float
    n_substeps_target: int
    n_substeps_completed: int
    is_finite: bool
    diverged: bool
    terminated_early: bool
    term_reason: str
    anomaly_flags: List[str] = field(default_factory=list)
    max_ncon: int = 0
    mj_warning_count: int = 0
    wall_time_s: float = 0.0
    mean_step_us: float = 0.0
    first_contact_ms: Optional[float] = None
    first_20ms_max_mud_force_N: float = 0.0
    max_sinkage_mm: float = float("nan")
    peak_force_N: float = float("nan")
    min_force_N: float = float("nan")
    net_impulse_Ns: float = float("nan")
    pos_impulse_Ns: float = float("nan")
    neg_impulse_Ns: float = float("nan")
    final_pelvis_z_m: float = float("nan")
    last_0p2s_F_std_N: float = float("nan")
    max_abs_foot_pitch_deg: float = float("nan")
    max_abs_foot_roll_deg: float = float("nan")
    max_abs_foot_angvel_rad_s: float = float("nan")
    max_abs_foot_torque_Nm: float = float("nan")
    end_left_depth_mm: float = float("nan")
    end_right_depth_mm: float = float("nan")
    # WB predictor-vs-actual diagnostics (0 for EX/EQ06/NOMUD)
    v_pred_err_rms: float = 0.0
    v_pred_err_p95: float = 0.0
    v_pred_err_max: float = 0.0
    v_pred_worst_step: int = -1
    patch_vel_err_rms_mps: float = 0.0
    patch_vel_err_max_mps: float = 0.0
    visc_force_mismatch_rms_N: float = 0.0
    visc_force_mismatch_p95_N: float = 0.0
    visc_force_mismatch_max_N: float = 0.0
    visc_force_worst_step: int = -1
    max_linear_res_norm: float = 0.0
    max_decomp_err_N: float = 0.0
    pc_nonconverged_steps: int = 0
    step0_action_err_vs_m3: float = 0.0
    step0_obs_err_vs_m3: float = 0.0
    # Contact/reentry event counters (for G/H)
    had_full_airborne_after_contact: bool = False
    had_reentry_after_airborne: bool = False
    max_airborne_residual_force_N: float = 0.0
    # M3.7-R R3/R4 iteration & constraint telemetry
    pc_iters_max_used: int = 0
    pc_iters_mean_active: float = 0.0
    pc_tan_residual_max_N: float = 0.0
    pc_tan_residual_p95_N: float = 0.0
    active_cstr_steps: int = 0
    joint_limit_cstr_steps: int = 0

    def is_valid(self) -> bool:
        return (
            self.is_finite
            and (not self.diverged)
            and (not self.terminated_early)
            and (self.n_substeps_completed == self.n_substeps_target)
            and (len(self.anomaly_flags) == 0)
        )

    def to_dict(self) -> Dict[str, Any]:
        return sanitize_json_value(asdict(self))


def _compute_tangential_patch_forces(
    v_xy: np.ndarray,      # (16, 2)
    d1: np.ndarray,        # (16,)
    fz_mud: np.ndarray,    # (16,)
    patch_area: float,
    cfg: BatchedMudFootConfig,
) -> np.ndarray:
    """Exact numpy mirror of BatchedDualFootMudModel [Bounded Tangential Engineering Control]."""
    if not cfg.tangential_control_enabled:
        return np.zeros((16, 2), dtype=np.float64)
    v_norm = np.linalg.norm(v_xy, axis=-1)
    tan_active = (d1 > 0.0) & (v_norm > 1e-9)
    fn_pos = np.maximum(fz_mud, 0.0)
    f_coul = float(cfg.mu_tan) * fn_pos
    Lc = float(cfg.assumptions.Lc)
    f_visc = float(cfg.c_tan_Pa_s_per_m) * patch_area * np.minimum(d1 / Lc, 1.0) * v_norm
    cap = 1.5 * np.maximum(fn_pos, 50.0)
    f_mag = np.minimum(f_coul + f_visc, cap)
    denom = v_norm + float(cfg.v_tan_eps)
    scale = np.where(tan_active, -f_mag / denom, 0.0)
    return scale[:, None] * v_xy


def _assemble_foot_wrenches_world(
    f_xy: np.ndarray,          # (16, 2)
    f_z: np.ndarray,           # (16,)
    patch_pos_w: np.ndarray,   # (16, 3)
    foot_com_pos_w: np.ndarray,  # (2, 3)
) -> Tuple[np.ndarray, np.ndarray]:
    """Sum per-patch world forces (16, 3) into per-foot (F_total_w (2,3), tau_total_w (2,3)) about xipos."""
    f_all = np.concatenate([f_xy, f_z[:, None]], axis=-1)  # (16, 3)
    F_tot = np.zeros((2, 3), dtype=np.float64)
    tau_tot = np.zeros((2, 3), dtype=np.float64)
    for fi in range(2):
        sl = slice(fi * 8, (fi + 1) * 8)
        f_f = f_all[sl]
        arm = patch_pos_w[sl] - foot_com_pos_w[fi][None, :]
        F_tot[fi] = np.sum(f_f, axis=0)
        tau_tot[fi] = np.sum(np.cross(arm, f_f), axis=0)
    return F_tot, tau_tot


def _build_implicitfast_damping_diag(model: mujoco.MjModel) -> np.ndarray:
    """Exact diagonal velocity-derivative damping vector for MuJoCo implicitfast on G1 XML."""
    kd_dof = model.dof_damping.copy().astype(np.float64)
    for i in range(model.nu):
        jnt_id = int(model.actuator_trnid[i, 0])
        dof_adr = int(model.jnt_dofadr[jnt_id])
        kd_dof[dof_adr] += float(-model.actuator_biasprm[i, 2])
    return kd_dof


def _extract_foot_pitch_roll_deg(q_wxyz: np.ndarray) -> Tuple[float, float]:
    """Max abs pitch & roll in degrees across [L, R] feet (q_wxyz shape (2, 4))."""
    R = quat_wxyz_to_rotmat(torch.from_numpy(q_wxyz)).numpy()
    sin_th = np.clip(-R[:, 2, 0], -1.0, 1.0)
    pitch = np.rad2deg(np.arcsin(sin_th))
    roll = np.rad2deg(np.arctan2(R[:, 2, 1], R[:, 2, 2]))
    return float(np.max(np.abs(pitch))), float(np.max(np.abs(roll)))


def run_m37_simulation(
    sim_cfg: M37SimConfig,
    init_state_fn: Optional[Callable[[mujoco.MjModel, mujoco.MjData, Dict[str, Any]], None]] = None,
    external_pelvis_wrench_fn: Optional[Callable[[float], np.ndarray]] = None,
    external_pelvis_wrench_state_fn: Optional[Callable[[float, mujoco.MjModel, mujoco.MjData], np.ndarray]] = None,
    custom_targets_fn: Optional[Callable[[int, float], Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]] = None,
    archived_actions: Optional[np.ndarray] = None,
    actor: Optional[StandaloneDualActor] = None,
    xml_path: Path = DEFAULT_XML_PATH,
    meta_path: Path = DEFAULT_META_PATH,
    control_npz_path: Path = DEFAULT_M3_CONTROL_NPZ,
    ckpt_path: Path = DEFAULT_CKPT_PATH,
    record_full_traces: bool = True,
) -> Tuple[M37RunSummary, Dict[str, np.ndarray]]:
    """Run one complete M3.7 MuJoCo simulation trajectory with EX, EQ06, WB, or NOMUD."""
    if sim_cfg.method not in ("NOMUD", "EX", "EQ06", "WB"):
        raise ValueError(f"Unknown method: {sim_cfg.method!r}")

    t_wall0 = time.perf_counter()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    c_npz = np.load(control_npz_path, allow_pickle=False)
    m3_init = {
        "init_root_pos_w": np.asarray(c_npz["init_root_pos_w"][0], dtype=np.float64),
        "init_root_quat_wxyz": np.asarray(c_npz["init_root_quat_wxyz"][0], dtype=np.float64),
        "init_joint_pos": np.asarray(c_npz["init_joint_pos"][0], dtype=np.float64),
        "init_joint_vel": np.asarray(c_npz["init_joint_vel"][0], dtype=np.float64),
    }
    archived_obs0 = np.asarray(c_npz["obs_policy"][0, 0], dtype=np.float64)
    cmd = np.asarray(c_npz["command"][0, 0], dtype=np.float64)

    dt_s = sim_cfg.dt_ms * 1e-3
    decim = int(round(CONTROL_DT_S / dt_s))
    if abs(decim * dt_s - CONTROL_DT_S) > 1e-12:
        raise ValueError(f"dt_s={dt_s} does not evenly divide 20 ms")
    n_control_steps = int(round(sim_cfg.duration_s / CONTROL_DT_S))
    if abs(n_control_steps * CONTROL_DT_S - sim_cfg.duration_s) > 1e-12:
        raise ValueError(f"duration_s={sim_cfg.duration_s} is not a multiple of 20 ms")
    n_substeps = n_control_steps * decim

    if sim_cfg.control_mode == "fixed_actions" and archived_actions is None:
        archived_actions = np.asarray(c_npz["action"][:n_control_steps, 0], dtype=np.float64)
    if sim_cfg.control_mode == "closed_loop" and actor is None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        actor = StandaloneDualActor(ckpt["model_state_dict"])

    # Independent fresh MuJoCo model & data per run (zero cross-run state leakage!)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    data_pred = mujoco.MjData(model)  # Isolated predictor clone for WB ONLY
    model.opt.timestep = dt_s

    isaac_to_mj = np.asarray(meta["isaac_to_mj"], dtype=np.int64)
    lower_ids = np.asarray(meta["lower_limb_gain_ids_isaac"], dtype=np.int64)
    q_def_isaac = np.asarray(meta["default_joint_pos_isaac"], dtype=np.float64)
    base_kp_isaac = np.asarray(meta["base_kp_isaac"], dtype=np.float64)
    base_kd_isaac = np.asarray(meta["base_kd_isaac"], dtype=np.float64)
    soft_lo = np.asarray(meta["soft_joint_pos_low_isaac"], dtype=np.float64)
    soft_hi = np.asarray(meta["soft_joint_pos_high_isaac"], dtype=np.float64)

    left_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"))
    right_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"))
    pelvis_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"))

    if init_state_fn is not None:
        init_state_fn(model, data, meta)
    else:
        _reset_to_m3_init(model, data, meta, m3_init)

    # W25 raw D4-A channels (16 patches = (1, 2, 8), CPU float64, NO hard bottom)
    sole = G1SoleGeometry()
    pts_local, dA = build_sole_local_points(sole, nx=4, ny=2)
    params = TABLE_S1_VERTICAL[25]
    assumptions = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)
    mud_cfg = BatchedMudFootConfig(
        params=params,
        assumptions=assumptions,
        use_viscous_implicit_06kg=(sim_cfg.method == "EQ06"),
        tangential_control_enabled=sim_cfg.tangential_enabled,
        suction_enabled=True,
        hard_bottom_z_m=None,
        mud_surface_z=sim_cfg.mud_surface_z,
    )
    channels = BatchedScalarMudChannel(
        batch_shape=(1, 2, 8),
        params=params,
        assumptions=assumptions,
        sigma_Y_mode="table",
        device="cpu",
        dtype=torch.float64,
    )
    channels.reset()
    prev_d = torch.zeros((1, 2, 8), dtype=torch.float64)
    prev_u = torch.zeros((1, 2, 8), dtype=torch.float64)
    c_patch_full = float(dA * params.eta_inf / assumptions.Lc)
    eq06_visc_scale = 1.0 / (1.0 + dt_s * c_patch_full / max(float(mud_cfg.ankle_eff_mass_kg) / 8.0, 1e-4))

    kp_lower = base_kp_isaac[lower_ids].copy()
    kd_lower = base_kd_isaac[lower_ids].copy()
    executed_action = np.zeros(61, dtype=np.float64)
    phase = 0.0
    gate = 0.0

    def _build_obs_frame() -> np.ndarray:
        R_root = _quat_wxyz_to_rotmat(data.qpos[3:7])
        ang_vel_b = data.qvel[3:6].copy()
        proj_grav = R_root.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        q_rel = data.qpos[7:][isaac_to_mj] - q_def_isaac
        dq = data.qvel[6:][isaac_to_mj]
        ang = math.tau * phase
        phase_obs = np.array([math.sin(ang), math.cos(ang)], dtype=np.float64)
        return np.concatenate([ang_vel_b, proj_grav, cmd, q_rel, dq, executed_action, phase_obs])

    init_frame = _build_obs_frame()
    step0_obs_err = float(np.max(np.abs(init_frame - archived_obs0)))
    history_buf = np.tile(init_frame[None, :], (5, 1))

    # Buffers
    t_start_s = np.arange(n_substeps, dtype=np.float64) * dt_s
    t_end_s = (np.arange(n_substeps, dtype=np.float64) + 1.0) * dt_s
    F_mud_z_total = np.full(n_substeps, np.nan, dtype=np.float64)
    foot_mud_fz = np.full((n_substeps, 2), np.nan, dtype=np.float64)
    foot_max_sinkage_m = np.full((n_substeps, 2), np.nan, dtype=np.float64)
    root_pos_w = np.full((n_substeps, 3), np.nan, dtype=np.float64)
    foot_link_pos_w = np.full((n_substeps, 2, 3), np.nan, dtype=np.float64)
    foot_link_quat_wxyz = np.full((n_substeps, 2, 4), np.nan, dtype=np.float64)
    foot_torque_norm = np.full((n_substeps, 2), np.nan, dtype=np.float64)
    foot_angvel_norm = np.full((n_substeps, 2), np.nan, dtype=np.float64)

    # WB diagnostics arrays
    v_pred_err_arr = np.zeros(n_substeps, dtype=np.float64)
    patch_vel_err_arr = np.zeros(n_substeps, dtype=np.float64)
    visc_force_mismatch_arr = np.zeros(n_substeps, dtype=np.float64)
    lin_res_arr = np.zeros(n_substeps, dtype=np.float64)
    pc_iters_arr = np.zeros(n_substeps, dtype=np.int32)
    pc_tan_res_arr = np.zeros(n_substeps, dtype=np.float64)
    pc_conv_arr = np.ones(n_substeps, dtype=bool)
    nefc_arr = np.zeros(n_substeps, dtype=np.int32)
    n_limit_cstr_arr = np.zeros(n_substeps, dtype=np.int32)
    max_q_thix_arr = np.zeros(n_substeps, dtype=np.float64)
    max_s_suction_arr = np.zeros(n_substeps, dtype=np.float64)
    min_xi_arr = np.ones(n_substeps, dtype=np.float64)
    foot_pitch_arr = np.zeros(n_substeps, dtype=np.float64)
    foot_roll_arr = np.zeros(n_substeps, dtype=np.float64)
    pelvis_ext_arr = np.zeros((n_substeps, 6), dtype=np.float64)
    q_ref_hist = np.zeros((n_control_steps, 37), dtype=np.float64)
    kp_hist = np.zeros((n_control_steps, 12), dtype=np.float64)
    kd_hist = np.zeros((n_control_steps, 12), dtype=np.float64)

    diverged = False
    terminated_early = False
    term_reason = "none"
    anomalies: List[str] = []
    max_ncon = 0
    mj_warn_count = 0
    first_contact_ms: Optional[float] = None
    had_contact = False
    had_airborne_after_contact = False
    had_reentry = False
    max_airborne_res_F = 0.0
    max_decomp_err = 0.0
    pc_nonconv = 0
    step0_action_err = 0.0
    max_pitch_deg = 0.0
    max_roll_deg = 0.0
    sub_idx = 0

    with torch.inference_mode():
        for cstep in range(n_control_steps):
            if sim_cfg.control_mode == "fixed_actions":
                assert archived_actions is not None
                raw_act = archived_actions[cstep].copy()
                if cstep == 0:
                    step0_action_err = float(np.max(np.abs(raw_act - archived_actions[0])))
                q_ref_isaac, kp_lower, kd_lower, executed_action = _apply_g1_action_to_mujoco(
                    raw_act, kp_lower, kd_lower, q_def_isaac, base_kp_isaac, base_kd_isaac,
                    soft_lo, soft_hi, lower_ids, isaac_to_mj, model, data,
                )
            elif sim_cfg.control_mode == "closed_loop":
                assert actor is not None
                frame = _build_obs_frame()
                if cstep > 0:
                    history_buf[:-1] = history_buf[1:]
                    history_buf[-1] = frame
                raw_act = actor.act_inference(
                    torch.from_numpy(frame[None, :]).float(),
                    torch.from_numpy(history_buf[None, :, :]).float(),
                )
                if cstep == 0:
                    step0_action_err = float(np.max(np.abs(raw_act - np.asarray(c_npz["action"][0, 0], dtype=np.float64))))
                q_ref_isaac, kp_lower, kd_lower, executed_action = _apply_g1_action_to_mujoco(
                    raw_act, kp_lower, kd_lower, q_def_isaac, base_kp_isaac, base_kd_isaac,
                    soft_lo, soft_hi, lower_ids, isaac_to_mj, model, data,
                )
            elif sim_cfg.control_mode == "default_pd":
                q_ref_isaac = q_def_isaac.copy()
                kp_lower = base_kp_isaac[lower_ids].copy()
                kd_lower = base_kd_isaac[lower_ids].copy()
                for i_isaac, i_mj in enumerate(isaac_to_mj):
                    data.ctrl[int(i_mj)] = q_ref_isaac[i_isaac]
                for k_loc, i_isaac in enumerate(lower_ids):
                    i_mj = int(isaac_to_mj[int(i_isaac)])
                    model.actuator_gainprm[i_mj, 0] = kp_lower[k_loc]
                    model.actuator_biasprm[i_mj, 1] = -kp_lower[k_loc]
                    model.actuator_biasprm[i_mj, 2] = -kd_lower[k_loc]
            elif sim_cfg.control_mode == "custom_targets":
                assert custom_targets_fn is not None
                q_ref_isaac, kp_ov, kd_ov = custom_targets_fn(cstep, cstep * CONTROL_DT_S)
                if kp_ov is not None:
                    kp_lower = kp_ov.copy()
                if kd_ov is not None:
                    kd_lower = kd_ov.copy()
                for i_isaac, i_mj in enumerate(isaac_to_mj):
                    data.ctrl[int(i_mj)] = q_ref_isaac[i_isaac]
                for k_loc, i_isaac in enumerate(lower_ids):
                    i_mj = int(isaac_to_mj[int(i_isaac)])
                    model.actuator_gainprm[i_mj, 0] = kp_lower[k_loc]
                    model.actuator_biasprm[i_mj, 1] = -kp_lower[k_loc]
                    model.actuator_biasprm[i_mj, 2] = -kd_lower[k_loc]
            else:
                raise ValueError(f"Unknown control_mode: {sim_cfg.control_mode!r}")

            q_ref_hist[cstep] = q_ref_isaac
            kp_hist[cstep] = kp_lower
            kd_hist[cstep] = kd_lower
            kd_dof_cur = _build_implicitfast_damping_diag(model)
            A_pd_extra = dt_s * np.diag(kd_dof_cur)

            for _ in range(decim):
                t_now = float(t_start_s[sub_idx])
                if external_pelvis_wrench_state_fn is not None:
                    pelvis_ext = external_pelvis_wrench_state_fn(t_now, model, data)
                elif external_pelvis_wrench_fn is not None:
                    pelvis_ext = external_pelvis_wrench_fn(t_now)
                else:
                    pelvis_ext = None
                if pelvis_ext is not None:
                    pelvis_ext_arr[sub_idx] = pelvis_ext

                # 1. Step-start kinematics at t_now = sub_idx * dt_s
                fp0, fq0, fc0, flv0, fav0 = _read_foot_state_world(model, data, left_bid, right_bid)
                R0 = quat_wxyz_to_rotmat(torch.from_numpy(fq0)).numpy()  # (2, 3, 3)
                patch_pos_w = np.zeros((16, 3), dtype=np.float64)
                patch_vel_w = np.zeros((16, 3), dtype=np.float64)
                for fi in range(2):
                    sl = slice(fi * 8, (fi + 1) * 8)
                    r_w = fp0[fi][None, :] + (pts_local @ R0[fi].T)
                    arm = r_w - fc0[fi][None, :]
                    v_w = flv0[fi][None, :] + np.cross(fav0[fi][None, :], arm)
                    patch_pos_w[sl] = r_w
                    patch_vel_w[sl] = v_w

                d1_flat = np.maximum(0.0, sim_cfg.mud_surface_z - patch_pos_w[:, 2])
                u1_flat = -patch_vel_w[:, 2]  # downward positive

                if sim_cfg.method == "NOMUD":
                    F_tot = np.zeros((2, 3), dtype=np.float64)
                    tau_tot = np.zeros((2, 3), dtype=np.float64)
                    fz_mud_16 = np.zeros(16, dtype=np.float64)
                    in_mud_16 = np.zeros(16, dtype=bool)
                else:
                    # Commit D4-A channel state ONCE per physics substep
                    d1_t = torch.from_numpy(d1_flat.reshape(1, 2, 8))
                    u1_t = torch.from_numpy(u1_flat.reshape(1, 2, 8))
                    ch_out = channels.step(
                        prev_d, prev_u, d1_t, u1_t, dt_s,
                        d_mid=0.5 * (prev_d + d1_t), u_mid=0.5 * (prev_u + u1_t), release_on_zero=True,
                    )
                    prev_d = d1_t
                    prev_u = u1_t

                    in_mud_16 = (ch_out.in_contact & (d1_t > 0.0)).reshape(-1).numpy()
                    sig_b_16 = ch_out.sigma_b.reshape(-1).numpy()
                    q_thix_16 = channels.q.reshape(-1).numpy()
                    s_suc_16 = channels.s.reshape(-1).numpy()
                    xi_16 = channels.xi.reshape(-1).numpy()
                    max_q_thix_arr[sub_idx] = float(np.max(np.abs(q_thix_16)))
                    max_s_suction_arr[sub_idx] = float(np.max(np.abs(s_suc_16)))
                    min_xi_arr[sub_idx] = float(np.min(xi_16))
                    sig_s_16 = np.where(in_mud_16, ch_out.sigma_s_gated.reshape(-1).numpy(), 0.0)
                    f_n_nonvisc = np.where(in_mud_16, dA * (sig_b_16 + q_thix_16 + sig_s_16), 0.0)
                    c_active_16 = np.where(in_mud_16, c_patch_full, 0.0)

                    # Exact EX decomposition check
                    f_n_visc_ex = c_active_16 * u1_flat  # = -c_active_16 * v_w_z
                    fz_ex_direct = np.where(
                        in_mud_16,
                        dA * (sig_b_16 + q_thix_16 + params.eta_inf * (u1_flat / assumptions.Lc) + sig_s_16),
                        0.0,
                    )
                    max_decomp_err = max(max_decomp_err, float(np.max(np.abs((f_n_nonvisc + f_n_visc_ex) - fz_ex_direct))))

                    if sim_cfg.method == "EX":
                        fz_mud_16 = f_n_nonvisc + f_n_visc_ex
                        f_xy_16 = _compute_tangential_patch_forces(patch_vel_w[:, :2], d1_flat, fz_mud_16, dA, mud_cfg)
                        F_tot, tau_tot = _assemble_foot_wrenches_world(f_xy_16, fz_mud_16, patch_pos_w, fc0)
                    elif sim_cfg.method == "EQ06":
                        fz_mud_16 = f_n_nonvisc + (c_active_16 * u1_flat * eq06_visc_scale)
                        f_xy_16 = _compute_tangential_patch_forces(patch_vel_w[:, :2], d1_flat, fz_mud_16, dA, mud_cfg)
                        F_tot, tau_tot = _assemble_foot_wrenches_world(f_xy_16, fz_mud_16, patch_pos_w, fc0)
                    else:
                        # WB: Whole-Body Semi-Implicit via cloned free-step predictor + M3.6 solver
                        if not np.any(in_mud_16):
                            fz_mud_16 = np.zeros(16, dtype=np.float64)
                            f_xy_16 = np.zeros((16, 2), dtype=np.float64)
                            F_tot = np.zeros((2, 3), dtype=np.float64)
                            tau_tot = np.zeros((2, 3), dtype=np.float64)
                            v_pred_step = None
                            J_z_step = None
                            f_visc_wb_step = np.zeros(16, dtype=np.float64)
                        else:
                            lin = extract_g1_linearization(model, data, mud_surface_z=sim_cfg.mud_surface_z)
                            M_eff = lin.M + A_pd_extra
                            f_tan_est = _compute_tangential_patch_forces(
                                patch_vel_w[:, :2], d1_flat, f_n_nonvisc, dA, mud_cfg
                            )
                            pc_iters = 1 if (not sim_cfg.tangential_enabled or sim_cfg.wb_freeze_tangential) else max(1, sim_cfg.wb_max_pc_iters)
                            pc_conv = False
                            wb_res = None
                            iters_used = 0
                            tan_diff = 0.0
                            for _it in range(pc_iters):
                                iters_used = _it + 1
                                F_nv, tau_nv = _assemble_foot_wrenches_world(f_tan_est, f_n_nonvisc, patch_pos_w, fc0)
                                # Clone step-start state into isolated data_pred
                                data_pred.qpos[:] = data.qpos
                                data_pred.qvel[:] = data.qvel
                                data_pred.ctrl[:] = data.ctrl
                                data_pred.time = data.time
                                data_pred.qacc_warmstart[:] = data.qacc_warmstart
                                data_pred.xfrc_applied[:] = 0.0
                                if pelvis_ext is not None:
                                    data_pred.xfrc_applied[pelvis_bid] = pelvis_ext
                                data_pred.xfrc_applied[left_bid, :3] = F_nv[0]
                                data_pred.xfrc_applied[left_bid, 3:6] = tau_nv[0]
                                data_pred.xfrc_applied[right_bid, :3] = F_nv[1]
                                data_pred.xfrc_applied[right_bid, 3:6] = tau_nv[1]
                                mujoco.mj_step(model, data_pred)
                                v_free = data_pred.qvel.copy()

                                Q_other = (M_eff @ v_free - lin.M @ lin.qvel) / dt_s
                                wb_res = solve_whole_body_viscous_step(
                                    M=lin.M,
                                    v=lin.qvel,
                                    h=dt_s,
                                    J=lin.J_z,
                                    c=c_active_16,
                                    Q_other=Q_other,
                                    A_pd_extra=A_pd_extra,
                                )
                                fz_wb = f_n_nonvisc + wb_res.patch_force_visc
                                if not sim_cfg.tangential_enabled or sim_cfg.wb_freeze_tangential:
                                    f_tan_new = f_tan_est
                                    tan_diff = 0.0
                                    pc_conv = True
                                    break
                                f_tan_new = _compute_tangential_patch_forces(
                                    patch_vel_w[:, :2], d1_flat, fz_wb, dA, mud_cfg
                                )
                                tan_diff = float(np.max(np.abs(f_tan_new - f_tan_est)))
                                f_tan_est = f_tan_new
                                if tan_diff <= sim_cfg.wb_pc_tol_N:
                                    pc_conv = True
                                    break
                            pc_iters_arr[sub_idx] = iters_used
                            pc_tan_res_arr[sub_idx] = tan_diff
                            pc_conv_arr[sub_idx] = pc_conv
                            if not pc_conv:
                                pc_nonconv += 1
                            assert wb_res is not None
                            fz_mud_16 = f_n_nonvisc + wb_res.patch_force_visc
                            f_xy_16 = f_tan_est
                            F_tot, tau_tot = _assemble_foot_wrenches_world(f_xy_16, fz_mud_16, patch_pos_w, fc0)
                            v_pred_step = wb_res.v1
                            J_z_step = lin.J_z
                            f_visc_wb_step = wb_res.patch_force_visc
                            lin_res_arr[sub_idx] = wb_res.normalized_linear_residual

                if not (np.all(np.isfinite(F_tot)) and np.all(np.isfinite(tau_tot))):
                    diverged = True
                    anomalies.append(f"non_finite_wrench_step_{sub_idx}")
                    break

                # 2. Apply wrench ONCE to real data and advance ONE physics substep
                data.xfrc_applied[:] = 0.0
                if pelvis_ext is not None:
                    data.xfrc_applied[pelvis_bid] = pelvis_ext
                data.xfrc_applied[left_bid, :3] = F_tot[0]
                data.xfrc_applied[left_bid, 3:6] = tau_tot[0]
                data.xfrc_applied[right_bid, :3] = F_tot[1]
                data.xfrc_applied[right_bid, 3:6] = tau_tot[1]

                warn_before = int(np.sum(data.warning.number))
                mujoco.mj_step(model, data)
                warn_after = int(np.sum(data.warning.number))
                if warn_after > warn_before:
                    mj_warn_count += (warn_after - warn_before)

                max_ncon = max(max_ncon, int(data.ncon))
                nefc_now = int(data.nefc)
                nefc_arr[sub_idx] = nefc_now
                if nefc_now > 0:
                    efc_t = np.asarray(data.efc_type[:nefc_now], dtype=np.int32)
                    n_limit_cstr_arr[sub_idx] = int(np.sum(efc_t == int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)))
                v_actual = data.qvel.copy()

                # Record WB predictor-vs-actual diagnostics
                if sim_cfg.method == "WB" and np.any(in_mud_16):
                    assert v_pred_step is not None and J_z_step is not None
                    v_pred_err_arr[sub_idx] = float(np.max(np.abs(v_pred_step - v_actual)))
                    patch_vel_err_arr[sub_idx] = float(np.max(np.abs(J_z_step @ (v_pred_step - v_actual))))
                    f_visc_from_actual = -c_active_16 * (J_z_step @ v_actual)
                    visc_force_mismatch_arr[sub_idx] = float(np.max(np.abs(f_visc_wb_step - f_visc_from_actual)))

                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                mujoco.mj_comVel(model, data)
                mujoco.mj_subtreeVel(model, data)

                if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                    diverged = True
                    anomalies.append(f"non_finite_state_step_{sub_idx}")
                    break
                if abs(float(data.qpos[2])) > sim_cfg.blowup_pos_m or float(np.max(np.abs(data.qvel))) > sim_cfg.blowup_vel:
                    diverged = True
                    anomalies.append(f"blowup_step_{sub_idx}(z={data.qpos[2]:.3e},vmax={np.max(np.abs(data.qvel)):.3e})")
                    break

                # Record step-start forces/sinkage & step-end poses
                fz_L = float(np.sum(fz_mud_16[:8]))
                fz_R = float(np.sum(fz_mud_16[8:]))
                foot_mud_fz[sub_idx, 0] = fz_L
                foot_mud_fz[sub_idx, 1] = fz_R
                F_mud_z_total[sub_idx] = fz_L + fz_R
                d_L = float(np.max(d1_flat[:8]))
                d_R = float(np.max(d1_flat[8:]))
                foot_max_sinkage_m[sub_idx, 0] = d_L
                foot_max_sinkage_m[sub_idx, 1] = d_R

                in_any = bool(np.any(in_mud_16))
                if in_any:
                    if first_contact_ms is None:
                        first_contact_ms = float(t_now * 1000.0)
                    if had_airborne_after_contact:
                        had_reentry = True
                    had_contact = True
                else:
                    if had_contact:
                        had_airborne_after_contact = True
                    max_airborne_res_F = max(max_airborne_res_F, abs(fz_L + fz_R))

                root_pos_w[sub_idx] = data.qpos[:3]
                foot_link_pos_w[sub_idx, 0] = data.xpos[left_bid]
                foot_link_pos_w[sub_idx, 1] = data.xpos[right_bid]
                foot_link_quat_wxyz[sub_idx, 0] = data.xquat[left_bid]
                foot_link_quat_wxyz[sub_idx, 1] = data.xquat[right_bid]
                foot_torque_norm[sub_idx, 0] = float(np.linalg.norm(tau_tot[0]))
                foot_torque_norm[sub_idx, 1] = float(np.linalg.norm(tau_tot[1]))
                foot_angvel_norm[sub_idx, 0] = float(np.linalg.norm(fav0[0]))
                foot_angvel_norm[sub_idx, 1] = float(np.linalg.norm(fav0[1]))
                p_deg, r_deg = _extract_foot_pitch_roll_deg(foot_link_quat_wxyz[sub_idx])
                foot_pitch_arr[sub_idx] = p_deg
                foot_roll_arr[sub_idx] = r_deg
                max_pitch_deg = max(max_pitch_deg, p_deg)
                max_roll_deg = max(max_roll_deg, r_deg)
                sub_idx += 1

                if sim_cfg.fall_pelvis_z_m is not None and float(data.qpos[2]) < sim_cfg.fall_pelvis_z_m:
                    terminated_early = True
                    term_reason = f"policy_fall_pelvis_z<{sim_cfg.fall_pelvis_z_m:.2f}m_at_{t_end_s[sub_idx-1]:.4f}s"
                    break

            if diverged or terminated_early:
                break

            # Advance MotionPhase after control step
            trans = math.hypot(float(cmd[0]), float(cmd[1]))
            mag = max(trans, abs(float(cmd[2])))
            g_now = _smoothstep((mag - 0.05) / 0.20)
            walk_p = 1.2 - 0.4 * max(0.0, min(1.0, trans / 2.0))
            turn_p = 1.2 + (0.8 - 1.2) * max(0.0, min(1.0, abs(float(cmd[2]))))
            period = walk_p if trans > 0.05 else turn_p
            phase = (phase + CONTROL_DT_S * g_now / period) % 1.0
            gate = max(g_now, max(0.0, gate - CONTROL_DT_S / 0.30))

    wall_s = time.perf_counter() - t_wall0
    if max_ncon > 0:
        anomalies.append(f"unexpected_rigid_contacts(max_ncon={max_ncon})")
    if mj_warn_count > 0:
        anomalies.append(f"mujoco_warnings(count={mj_warn_count})")

    n_done = sub_idx
    is_finite = bool(
        (not diverged)
        and n_done > 0
        and (n_done == n_substeps or terminated_early)
        and np.all(np.isfinite(F_mud_z_total[:n_done]))
        and np.all(np.isfinite(root_pos_w[:n_done]))
    )
    if not is_finite and not anomalies:
        anomalies.append("incomplete_or_non_finite_run")

    if is_finite:
        fz_v = F_mud_z_total[:n_done]
        sink_v = foot_max_sinkage_m[:n_done]
        n_tail = min(n_done, int(round(0.20 / dt_s)))
        last_std = float(np.std(fz_v[-n_tail:]))
        n_20ms = min(n_done, decim)
        first_20ms_F = float(np.max(np.abs(fz_v[:n_20ms])))
        max_sink_mm = float(np.max(sink_v) * 1000.0)
        peak_F = float(np.max(fz_v))
        min_F = float(np.min(fz_v))
        net_imp = float(np.sum(fz_v) * dt_s)
        pos_imp = float(np.sum(np.maximum(fz_v, 0.0)) * dt_s)
        neg_imp = float(np.sum(np.minimum(fz_v, 0.0)) * dt_s)
        final_pz = float(root_pos_w[n_done - 1, 2])
        end_d, _, _ = _geom_endpoint_decomp_mm(foot_link_pos_w[n_done - 1], foot_link_quat_wxyz[n_done - 1], sole)
        max_tau = float(np.max(foot_torque_norm[:n_done]))
        max_angv = float(np.max(foot_angvel_norm[:n_done]))

        ve = v_pred_err_arr[:n_done]
        pe = patch_vel_err_arr[:n_done]
        fe = visc_force_mismatch_arr[:n_done]
        v_rms = float(np.sqrt(np.mean(ve * ve)))
        v_p95 = float(np.percentile(ve, 95))
        v_max = float(np.max(ve))
        v_worst = int(np.argmax(ve)) if v_max > 0.0 else -1
        p_rms = float(np.sqrt(np.mean(pe * pe)))
        p_max = float(np.max(pe))
        f_rms = float(np.sqrt(np.mean(fe * fe)))
        f_p95 = float(np.percentile(fe, 95))
        f_max = float(np.max(fe))
        f_worst = int(np.argmax(fe)) if f_max > 0.0 else -1
        max_lin_res = float(np.max(lin_res_arr[:n_done]))
        pci = pc_iters_arr[:n_done]
        pct = pc_tan_res_arr[:n_done]
        pc_iters_max_u = int(np.max(pci)) if n_done > 0 else 0
        active_pc = pci[pci > 0]
        pc_iters_mean_a = float(np.mean(active_pc)) if len(active_pc) > 0 else 0.0
        pc_tan_res_max = float(np.max(pct)) if n_done > 0 else 0.0
        pc_tan_res_p95 = float(np.percentile(pct, 95)) if n_done > 0 else 0.0
        active_cstr_cnt = int(np.sum(nefc_arr[:n_done] > 0))
        limit_cstr_cnt = int(np.sum(n_limit_cstr_arr[:n_done] > 0))
    else:
        last_std = first_20ms_F = max_sink_mm = peak_F = min_F = net_imp = pos_imp = neg_imp = final_pz = float("nan")
        end_d = np.array([np.nan, np.nan])
        max_tau = max_angv = float("nan")
        v_rms = v_p95 = v_max = p_rms = p_max = f_rms = f_p95 = f_max = max_lin_res = 0.0
        v_worst = f_worst = -1
        pc_iters_max_u = active_cstr_cnt = limit_cstr_cnt = 0
        pc_iters_mean_a = pc_tan_res_max = pc_tan_res_p95 = 0.0

    summary = M37RunSummary(
        case_id=sim_cfg.case_id,
        method=sim_cfg.method,
        dt_ms=sim_cfg.dt_ms,
        dt_s=dt_s,
        duration_s=sim_cfg.duration_s,
        n_substeps_target=n_substeps,
        n_substeps_completed=n_done,
        is_finite=is_finite,
        diverged=diverged,
        terminated_early=terminated_early,
        term_reason=term_reason,
        anomaly_flags=anomalies,
        max_ncon=max_ncon,
        mj_warning_count=mj_warn_count,
        wall_time_s=wall_s,
        mean_step_us=(wall_s * 1e6 / max(n_done, 1)),
        first_contact_ms=first_contact_ms,
        first_20ms_max_mud_force_N=first_20ms_F,
        max_sinkage_mm=max_sink_mm,
        peak_force_N=peak_F,
        min_force_N=min_F,
        net_impulse_Ns=net_imp,
        pos_impulse_Ns=pos_imp,
        neg_impulse_Ns=neg_imp,
        final_pelvis_z_m=final_pz,
        last_0p2s_F_std_N=last_std,
        max_abs_foot_pitch_deg=max_pitch_deg if is_finite else float("nan"),
        max_abs_foot_roll_deg=max_roll_deg if is_finite else float("nan"),
        max_abs_foot_angvel_rad_s=max_angv,
        max_abs_foot_torque_Nm=max_tau,
        end_left_depth_mm=float(end_d[0]),
        end_right_depth_mm=float(end_d[1]),
        v_pred_err_rms=v_rms,
        v_pred_err_p95=v_p95,
        v_pred_err_max=v_max,
        v_pred_worst_step=v_worst,
        patch_vel_err_rms_mps=p_rms,
        patch_vel_err_max_mps=p_max,
        visc_force_mismatch_rms_N=f_rms,
        visc_force_mismatch_p95_N=f_p95,
        visc_force_mismatch_max_N=f_max,
        visc_force_worst_step=f_worst,
        max_linear_res_norm=max_lin_res,
        max_decomp_err_N=max_decomp_err,
        pc_nonconverged_steps=pc_nonconv,
        step0_action_err_vs_m3=step0_action_err,
        step0_obs_err_vs_m3=step0_obs_err,
        had_full_airborne_after_contact=had_airborne_after_contact,
        had_reentry_after_airborne=had_reentry,
        max_airborne_residual_force_N=max_airborne_res_F,
        pc_iters_max_used=pc_iters_max_u,
        pc_iters_mean_active=pc_iters_mean_a,
        pc_tan_residual_max_N=pc_tan_res_max,
        pc_tan_residual_p95_N=pc_tan_res_p95,
        active_cstr_steps=active_cstr_cnt,
        joint_limit_cstr_steps=limit_cstr_cnt,
    )

    traces: Dict[str, np.ndarray] = {}
    if record_full_traces:
        traces = {
            "t_start_s": t_start_s[:n_done],
            "t_end_s": t_end_s[:n_done],
            "F_mud_z_total_N": F_mud_z_total[:n_done],
            "foot_mud_fz_N": foot_mud_fz[:n_done],
            "foot_max_sinkage_m": foot_max_sinkage_m[:n_done],
            "root_pos_w": root_pos_w[:n_done],
            "foot_link_pos_w": foot_link_pos_w[:n_done],
            "foot_link_quat_wxyz": foot_link_quat_wxyz[:n_done],
            "foot_pitch_deg": foot_pitch_arr[:n_done],
            "foot_roll_deg": foot_roll_arr[:n_done],
            "max_q_thix": max_q_thix_arr[:n_done],
            "max_s_suction": max_s_suction_arr[:n_done],
            "min_xi": min_xi_arr[:n_done],
            "v_pred_err_inf": v_pred_err_arr[:n_done],
            "visc_force_mismatch_N": visc_force_mismatch_arr[:n_done],
            "pc_iters_used": pc_iters_arr[:n_done],
            "pc_tan_residual_N": pc_tan_res_arr[:n_done],
            "pc_converged": pc_conv_arr[:n_done],
            "nefc": nefc_arr[:n_done],
            "n_limit_cstr": n_limit_cstr_arr[:n_done],
            "pelvis_ext_wrench": pelvis_ext_arr[:n_done],
            "q_ref_isaac": q_ref_hist,
            "kp_lower": kp_hist,
            "kd_lower": kd_hist,
        }
    return summary, traces
