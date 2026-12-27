"""M3.6 MuJoCo G1 whole-body mass matrix M (43x43) and 16-patch world +z Jacobian J_z (16x43) extractor.

Uses frozen `src/muddy_model_CPU_test/e4_mujoco/generated/g1_minimal_mud_noground.xml`
(nv = 43: 6 floating-base DOFs + 37 hinge joints) and official `G1SoleGeometry` (4x2 = 8 patches/foot,
16 patches total in order [L0..L7, R0..R7] matching `BatchedDualFootMudModel` `meshgrid(xc, yc, indexing='ij')`).

Linear viscous coefficient per patch (W25 raw D4-A, NO 0.6 kg approximation):
    c_i = dA * eta_inf / Lc   if r_w_z_i < mud_surface_z
    c_i = 0.0                 otherwise

Note: `submerged_mask` here is a geometric step-start depth mask (`d_i > 0`) only; in M3.7
multi-step integration, this mask must be aligned with D4-A's active contact mask without
double-updating internal D4-A channel state `(xi, q, s)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import mujoco
import numpy as np

from mud_GPU_env.params import G1SoleGeometry, MudConstitutiveParams, TABLE_S1_VERTICAL, UnresolvedAssumptions


@dataclass(frozen=True)
class G1WholeBodyLinearization:
    nv: int                        # 43
    n_patches: int                 # 16 (8 left + 8 right)
    M: np.ndarray                  # (43, 43) SPD generalized mass matrix
    qvel: np.ndarray               # (43,) generalized velocity
    J_z: np.ndarray                # (16, 43) world +z velocity Jacobian for all 16 patches
    c: np.ndarray                  # (16,) W25 raw D4-A viscous damping [N*s/m] (0 when airborne)
    patch_pos_w: np.ndarray        # (16, 3) world positions of all 16 patch centers
    patch_depths_m: np.ndarray     # (16,) max(0, mud_surface_z - patch_pos_w[:, 2])
    submerged_mask: np.ndarray     # (16,) bool (geometric step-start mask)
    left_bid: int
    right_bid: int
    foot_com_pos_w: np.ndarray     # (2, 3) true body COM xipos for [L, R]
    c_patch_full: float            # dA * eta_inf / Lc


def _resolve_foot_body_ids(model: mujoco.MjModel) -> Tuple[int, int]:
    """Resolve and validate left/right foot body IDs before any MuJoCo call (never allow -1)."""
    left_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"))
    right_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"))
    if left_bid < 0 or right_bid < 0:
        raise ValueError(
            f"Missing required foot body in MuJoCo model: left_ankle_roll_link={left_bid}, "
            f"right_ankle_roll_link={right_bid}"
        )
    return left_bid, right_bid


def _validate_state_arrays(model: mujoco.MjModel, qp: np.ndarray, qv: np.ndarray) -> None:
    """Validate qpos/qvel shapes, finiteness, and floating-base quaternion norm before MuJoCo writes."""
    if qp.ndim != 1 or qp.shape != (model.nq,):
        raise ValueError(f"qpos must have shape ({model.nq},), got {qp.shape}")
    if qv.ndim != 1 or qv.shape != (model.nv,):
        raise ValueError(f"qvel must have shape ({model.nv},), got {qv.shape}")
    if not np.all(np.isfinite(qp)):
        raise ValueError("qpos contains non-finite values")
    if not np.all(np.isfinite(qv)):
        raise ValueError("qvel contains non-finite values")
    # If joint 0 is a freejoint, validate its quaternion qpos[3:7] has non-zero finite norm
    if model.njnt > 0 and int(model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE):
        q_adr = int(model.jnt_qposadr[0])
        quat = qp[q_adr + 3 : q_adr + 7]
        q_norm = float(np.linalg.norm(quat))
        if not math.isfinite(q_norm) or q_norm <= 1e-8:
            raise ValueError(f"Invalid floating-base quaternion in qpos[{q_adr+3}:{q_adr+7}]: norm={q_norm:.3e}")


def build_sole_local_points(sole: G1SoleGeometry = G1SoleGeometry(), nx: int = 4, ny: int = 2) -> Tuple[np.ndarray, float]:
    """Return 8 local patch centers (8, 3) in ankle_roll_link frame and patch area dA."""
    if not math.isfinite(sole.flat_area) or sole.flat_area <= 0.0:
        raise ValueError(f"Invalid sole.flat_area={sole.flat_area}")
    xs = np.linspace(sole.x_min, sole.x_max, nx + 1, dtype=np.float64)
    ys = np.linspace(-sole.y_half, sole.y_half, ny + 1, dtype=np.float64)
    xc = 0.5 * (xs[:-1] + xs[1:])
    yc = 0.5 * (ys[:-1] + ys[1:])
    XX, YY = np.meshgrid(xc, yc, indexing="ij")
    ZZ = np.full(nx * ny, float(sole.z_sole), dtype=np.float64)
    pts = np.stack([XX.reshape(-1), YY.reshape(-1), ZZ], axis=-1)
    dA = float(sole.flat_area) / float(nx * ny)
    return pts, dA


def extract_g1_linearization(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qpos: Optional[np.ndarray] = None,
    qvel: Optional[np.ndarray] = None,
    params: MudConstitutiveParams = TABLE_S1_VERTICAL[25],
    assumptions: UnresolvedAssumptions = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02),
    sole: G1SoleGeometry = G1SoleGeometry(),
    mud_surface_z: float = 0.0,
) -> G1WholeBodyLinearization:
    """Extract (43x43 M, 16x43 J_z, 16 c) at a given G1 MuJoCo configuration with strict validation."""
    # 1. Validate foot body IDs, mud parameters, mud_surface_z, and state BEFORE touching data or MuJoCo
    left_bid, right_bid = _resolve_foot_body_ids(model)

    if isinstance(mud_surface_z, bool) or not isinstance(mud_surface_z, (int, float, np.floating, np.integer)):
        raise ValueError(f"mud_surface_z must be a finite real scalar, got {type(mud_surface_z).__name__}")
    surf_z = float(mud_surface_z)
    if not math.isfinite(surf_z):
        raise ValueError(f"mud_surface_z must be finite, got {mud_surface_z}")

    Lc = float(assumptions.Lc)
    eta_inf = float(params.eta_inf)
    if not math.isfinite(Lc) or Lc <= 0.0:
        raise ValueError(f"assumptions.Lc must be finite and > 0, got {assumptions.Lc}")
    if not math.isfinite(eta_inf) or eta_inf < 0.0:
        raise ValueError(f"params.eta_inf must be finite and >= 0, got {params.eta_inf}")

    qp_target = np.asarray(data.qpos if qpos is None else qpos, dtype=np.float64)
    qv_target = np.asarray(data.qvel if qvel is None else qvel, dtype=np.float64)
    _validate_state_arrays(model, qp_target, qv_target)

    pts_local, dA = build_sole_local_points(sole, nx=4, ny=2)
    c_patch_full = float(dA * eta_inf / Lc)
    if not math.isfinite(c_patch_full) or c_patch_full < 0.0:
        raise ValueError(f"Invalid computed c_patch_full={c_patch_full}")

    # 2. Safe to write validated state and evaluate MuJoCo kinematics/dynamics
    if qpos is not None:
        data.qpos[:] = qp_target
    if qvel is not None:
        data.qvel[:] = qv_target
    mujoco.mj_forward(model, data)

    nv = int(model.nv)
    M = np.zeros((nv, nv), dtype=np.float64)
    mujoco.mj_fullM(model, M, data.qM)
    M = 0.5 * (M + M.T)

    n_per_foot = pts_local.shape[0]
    n_patches = 2 * n_per_foot
    J_z = np.zeros((n_patches, nv), dtype=np.float64)
    patch_pos_w = np.zeros((n_patches, 3), dtype=np.float64)
    jacp = np.zeros((3, nv), dtype=np.float64)

    for foot_idx, bid in enumerate((left_bid, right_bid)):
        R_body = data.xmat[bid].reshape(3, 3)
        pos_body = data.xpos[bid]
        for p_idx in range(n_per_foot):
            row = foot_idx * n_per_foot + p_idx
            r_w = pos_body + R_body @ pts_local[p_idx]
            patch_pos_w[row] = r_w
            mujoco.mj_jac(model, data, jacp, None, r_w, bid)
            J_z[row, :] = jacp[2, :]

    if not (np.all(np.isfinite(M)) and np.all(np.isfinite(J_z)) and np.all(np.isfinite(patch_pos_w))):
        raise ValueError("Non-finite values returned by MuJoCo during G1 linearization extraction")

    patch_depths = np.maximum(0.0, surf_z - patch_pos_w[:, 2])
    submerged = patch_depths > 0.0
    c = np.where(submerged, c_patch_full, 0.0).astype(np.float64)
    foot_com_pos_w = np.stack([data.xipos[left_bid], data.xipos[right_bid]], axis=0).astype(np.float64)

    return G1WholeBodyLinearization(
        nv=nv,
        n_patches=n_patches,
        M=M,
        qvel=data.qvel.copy().astype(np.float64),
        J_z=J_z,
        c=c,
        patch_pos_w=patch_pos_w,
        patch_depths_m=patch_depths,
        submerged_mask=submerged,
        left_bid=left_bid,
        right_bid=right_bid,
        foot_com_pos_w=foot_com_pos_w,
        c_patch_full=c_patch_full,
    )


def compute_true_patch_z_velocities(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    lin: G1WholeBodyLinearization,
) -> np.ndarray:
    """Compute world +z velocities of all 16 patches via rigid-body kinematics v_com + omega x (r_w - xipos)."""
    if lin.left_bid < 0 or lin.right_bid < 0:
        raise ValueError(f"Invalid foot body IDs in linearization: left={lin.left_bid}, right={lin.right_bid}")
    v_z = np.zeros(lin.n_patches, dtype=np.float64)
    vel6 = np.zeros(6, dtype=np.float64)
    for foot_idx, bid in enumerate((lin.left_bid, lin.right_bid)):
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, vel6, 0)
        omega_w = vel6[:3]
        v_com_w = vel6[3:6]
        com_w = data.xipos[bid]
        for p_idx in range(8):
            row = foot_idx * 8 + p_idx
            arm = lin.patch_pos_w[row] - com_w
            v_pt = v_com_w + np.cross(omega_w, arm)
            v_z[row] = float(v_pt[2])
    return v_z


def compute_central_fd_jacobian_z(
    model: mujoco.MjModel,
    qpos_base: np.ndarray,
    sole: G1SoleGeometry = G1SoleGeometry(),
    eps: float = 1e-6,
) -> np.ndarray:
    """Independent central finite-difference Jacobian of 16 patch world +z positions via mj_integratePos."""
    left_bid, right_bid = _resolve_foot_body_ids(model)
    qp_arr = np.asarray(qpos_base, dtype=np.float64)
    _validate_state_arrays(model, qp_arr, np.zeros(model.nv, dtype=np.float64))

    nv = int(model.nv)
    pts_local, _ = build_sole_local_points(sole, nx=4, ny=2)
    data_tmp = mujoco.MjData(model)

    def _eval_patch_z(qp: np.ndarray) -> np.ndarray:
        data_tmp.qpos[:] = qp
        mujoco.mj_kinematics(model, data_tmp)
        zs = np.zeros(16, dtype=np.float64)
        for foot_idx, bid in enumerate((left_bid, right_bid)):
            R_b = data_tmp.xmat[bid].reshape(3, 3)
            p_b = data_tmp.xpos[bid]
            for p_idx in range(8):
                r_w = p_b + R_b @ pts_local[p_idx]
                zs[foot_idx * 8 + p_idx] = float(r_w[2])
        return zs

    J_fd = np.zeros((16, nv), dtype=np.float64)
    dq = np.zeros(nv, dtype=np.float64)
    for j in range(nv):
        dq[:] = 0.0
        dq[j] = 1.0
        qp_p = qp_arr.copy()
        qp_m = qp_arr.copy()
        mujoco.mj_integratePos(model, qp_p, dq, +eps)
        mujoco.mj_integratePos(model, qp_m, dq, -eps)
        J_fd[:, j] = (_eval_patch_z(qp_p) - _eval_patch_z(qp_m)) / (2.0 * eps)
    return J_fd


def check_com_wrench_mapping(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    lin: G1WholeBodyLinearization,
    patch_fz: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Verify J_z^T f_z == sum_{foot} (J_com^T F_tot + J_rot^T tau_com) about body COM xipos."""
    if lin.left_bid < 0 or lin.right_bid < 0:
        raise ValueError(f"Invalid foot body IDs in linearization: left={lin.left_bid}, right={lin.right_bid}")
    Q_from_patches = lin.J_z.T @ patch_fz
    Q_from_com = np.zeros(lin.nv, dtype=np.float64)
    jacp = np.zeros((3, lin.nv), dtype=np.float64)
    jacr = np.zeros((3, lin.nv), dtype=np.float64)

    for foot_idx, bid in enumerate((lin.left_bid, lin.right_bid)):
        sl = slice(foot_idx * 8, (foot_idx + 1) * 8)
        f_foot_z = patch_fz[sl]
        pts = lin.patch_pos_w[sl]
        com_w = data.xipos[bid]
        F_tot_w = np.array([0.0, 0.0, float(np.sum(f_foot_z))], dtype=np.float64)
        tau_com_w = np.zeros(3, dtype=np.float64)
        for p_idx in range(8):
            arm = pts[p_idx] - com_w
            f_vec = np.array([0.0, 0.0, float(f_foot_z[p_idx])], dtype=np.float64)
            tau_com_w += np.cross(arm, f_vec)
        mujoco.mj_jacBodyCom(model, data, jacp, jacr, bid)
        Q_from_com += jacp.T @ F_tot_w + jacr.T @ tau_com_w

    max_err = float(np.max(np.abs(Q_from_patches - Q_from_com)))
    return max_err, Q_from_patches, Q_from_com
