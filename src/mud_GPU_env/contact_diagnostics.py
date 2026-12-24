"""M2-C: Mud contact classification, replacement contact-time tracker, and non-foot fall diagnostics.

Replaces rigid-ground `ContactSensor` signals when rigid ground collision is disabled
under G1's virtual mud surface (z = env_origin_z + mud_surface_z).

Explicitly distinguishes three physical foot states:
  1. `is_submerged`: sole patch penetrates below virtual mud surface (`max_depth_m > depth_threshold_m`).
  2. `is_positive_support`: submerged AND upward vertical mud force exceeds `support_force_threshold_N`.
  3. `is_suction_only`: submerged AND NOT positive support AND actual negative suction component
     `F_suction_z < -suction_force_threshold_N` (never treats pure viscous drag with `F_suction_z == 0` as suction).

Integration boundaries (important for M3):
  - `MudContactTimeTracker` stores 2-column `(num_envs, 2)` `[left, right]` tensors and CANNOT be indexed
    directly with whole-body `ContactSensor` `foot_ids`; M3 integration must map `[0, 1]` explicitly.
  - `NonFootFallDetector` provides virtual-mud proximity & attitude diagnostics for groundless scenes;
    it does NOT replace physical self-collision sensing on legacy `ContactSensor` non-foot channels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from .batched_foot import BatchedFootWrenchOutput, quat_wxyz_to_rotmat

# Audit summary of legacy g1_gain modules relying on rigid ContactSensor (integration guide for M3)
LEGACY_G1_GAIN_CONTACT_AUDIT: Dict[str, Dict[str, str]] = {
    "src/g1_gain/action.py": {
        "legacy_dependency": "G1JointGainAction resolves sensor.body_names indices for left/right_ankle_roll_link and owns SupportTracker.",
        "mud_integration_note": "Keep foot_body_ids from robot.body_names; in M3 map 2-column MudContactTimeTracker.in_contact ([left, right]) into SupportTracker rather than indexing with whole-body foot_ids.",
    },
    "src/g1_gain/gait.py": {
        "legacy_dependency": "foot_state(), foot_landings(), swing_clearance_error(), refinement_clearance_error() read sensor.data.{current_contact_time, current_air_time, last_air_time} and sensor.compute_first_contact(step_dt) via whole-body foot_ids.",
        "mud_integration_note": "MudContactTimeTracker provides 2-column [left, right] timing tensors & compute_first_contact(step_dt) driven by positive_support (excluding suction_only); M3 must adapt indexing from whole-body foot_ids to [0, 1].",
    },
    "src/g1_gain/rewards.py": {
        "legacy_dependency": "feet_alternation() checks sensor.data.current_contact_time[:, action.foot_ids] > 0.",
        "mud_integration_note": "In M3, adapt feet_alternation to read MudContactTimeTracker.current_contact_time > 0 (2-column [left, right]).",
    },
    "src/g1_gain/evaluation.py": {
        "legacy_dependency": "sample_gain_replay() logs sensor.data.current_contact_time[:, term.foot_ids] > 0 and foot_landings(env).",
        "mud_integration_note": "In M3, log MudContactTimeTracker positive_support alongside separate submerged & suction_only flags.",
    },
    "inherited_G1FlatEnvCfg_terminations_and_rewards": {
        "legacy_dependency": "base_contact termination relies on ContactSensor non-foot collision forces (which still sense self-collisions but read zero against a virtual mud surface); feet_slide / feet_air_time rely on ContactSensor.",
        "mud_integration_note": "Add NonFootFallDetector as virtual-mud proximity/attitude fall diagnostic alongside (not silently discarding) self-collision sensing; adapt feet_air_time / feet_slide to 2-column MudContactTimeTracker in M3.",
    },
}


@dataclass
class MudContactClassification:
    is_submerged: Tensor         # (E, 2) bool
    is_positive_support: Tensor  # (E, 2) bool
    is_suction_only: Tensor      # (E, 2) bool


def classify_mud_contact(
    wrench_out: BatchedFootWrenchOutput,
    depth_threshold_m: float = 1e-4,
    support_force_threshold_N: float = 5.0,
    suction_force_threshold_N: float = 1.0,
) -> MudContactClassification:
    """Classify each foot into submerged, positive-support, and suction-only states."""
    is_submerged = wrench_out.max_depth_m > float(depth_threshold_m)
    fz_net = wrench_out.F_mud_z + wrench_out.F_hb_z
    is_positive_support = is_submerged & (fz_net > float(support_force_threshold_N))
    # Require genuine negative suction component (F_suction_z < -threshold), NOT pure viscous drag
    is_suction_only = (
        is_submerged
        & (~is_positive_support)
        & (wrench_out.F_suction_z < -float(suction_force_threshold_N))
    )
    return MudContactClassification(
        is_submerged=is_submerged,
        is_positive_support=is_positive_support,
        is_suction_only=is_suction_only,
    )


class MudContactTimeTracker:
    """Drop-in replacement for Isaac Lab ContactSensor contact/air timing tensors on virtual mud.

    Tracks `current_contact_time`, `last_contact_time`, `current_air_time`, `last_air_time`,
    and `compute_first_contact(step_dt)` using `is_positive_support` as stance contact, while
    separately accumulating `submerged_time` and `suction_only_time` for diagnostics.
    """

    def __init__(
        self,
        num_envs: int,
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
        depth_threshold_m: float = 1e-4,
        support_force_threshold_N: float = 5.0,
        suction_force_threshold_N: float = 1.0,
    ):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.dtype = dtype
        self.depth_threshold_m = float(depth_threshold_m)
        self.support_force_threshold_N = float(support_force_threshold_N)
        self.suction_force_threshold_N = float(suction_force_threshold_N)

        shape = (self.num_envs, 2)
        self.current_contact_time = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.last_contact_time = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.current_air_time = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.last_air_time = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.submerged_time = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.suction_only_time = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.in_contact = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.last_classification: Optional[MudContactClassification] = None

    def reset(self, env_ids: Optional[Union[Tensor, Sequence[int]]] = None) -> None:
        if env_ids is None:
            self.current_contact_time.zero_()
            self.last_contact_time.zero_()
            self.current_air_time.zero_()
            self.last_air_time.zero_()
            self.submerged_time.zero_()
            self.suction_only_time.zero_()
            self.in_contact.zero_()
            return

        idx = env_ids.to(device=self.device) if isinstance(env_ids, Tensor) else torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if idx.numel() == 0:
            return
        self.current_contact_time[idx] = 0.0
        self.last_contact_time[idx] = 0.0
        self.current_air_time[idx] = 0.0
        self.last_air_time[idx] = 0.0
        self.submerged_time[idx] = 0.0
        self.suction_only_time[idx] = 0.0
        self.in_contact[idx] = False

    def update(self, wrench_out: BatchedFootWrenchOutput, dt: float) -> MudContactClassification:
        """Advance contact/air timers by `dt` [s] from a single mud step output."""
        if dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {dt}")
        cls = classify_mud_contact(
            wrench_out,
            depth_threshold_m=self.depth_threshold_m,
            support_force_threshold_N=self.support_force_threshold_N,
            suction_force_threshold_N=self.suction_force_threshold_N,
        )
        c = cls.is_positive_support.to(device=self.device)
        first_contact = c & (~self.in_contact)
        first_air = (~c) & self.in_contact

        self.last_air_time = torch.where(first_contact, self.current_air_time, self.last_air_time)
        self.last_contact_time = torch.where(first_air, self.current_contact_time, self.last_contact_time)

        self.current_contact_time = torch.where(c, self.current_contact_time + float(dt), torch.zeros_like(self.current_contact_time))
        self.current_air_time = torch.where(~c, self.current_air_time + float(dt), torch.zeros_like(self.current_air_time))
        self.submerged_time = torch.where(
            cls.is_submerged.to(device=self.device),
            self.submerged_time + float(dt),
            torch.zeros_like(self.submerged_time),
        )
        self.suction_only_time = torch.where(
            cls.is_suction_only.to(device=self.device),
            self.suction_only_time + float(dt),
            torch.zeros_like(self.suction_only_time),
        )
        self.in_contact = c
        self.last_classification = cls
        return cls

    def compute_first_contact(self, step_dt: float) -> Tensor:
        """Return (E, 2) bool mask of feet that entered positive support within the last `step_dt`."""
        return self.in_contact & (self.current_contact_time <= float(step_dt) + 1e-6)


@dataclass
class FallDiagnosis:
    fallen: Tensor                 # (E,) bool
    pelvis_too_low: Tensor         # (E,) bool
    torso_too_low: Tensor          # (E,) bool
    bad_orientation: Tensor        # (E,) bool
    non_foot_below_mud: Tensor     # (E,) bool
    nonfinite_state: Tensor        # (E,) bool
    tilt_angle_rad: Tensor         # (E,) float
    min_non_foot_z_rel_m: Tensor   # (E,) float


class NonFootFallDetector:
    """Geometry- and attitude-based fall detector for groundless virtual mud scenes.

    Replaces rigid `base_contact` termination (which never fires when rigid ground is absent).
    """

    def __init__(
        self,
        pelvis_min_z_m: float = 0.35,
        torso_min_z_m: float = 0.25,
        max_tilt_deg: float = 60.0,
        non_foot_mud_margin_m: float = 0.02,
        mud_surface_z: float = 0.0,
    ):
        self.pelvis_min_z_m = float(pelvis_min_z_m)
        self.torso_min_z_m = float(torso_min_z_m)
        self.max_tilt_rad = math.radians(float(max_tilt_deg))
        self.non_foot_mud_margin_m = float(non_foot_mud_margin_m)
        self.mud_surface_z = float(mud_surface_z)

    def evaluate(
        self,
        pelvis_pos_rel: Tensor,
        pelvis_quat_wxyz: Tensor,
        torso_pos_rel: Tensor,
        non_foot_body_pos_rel: Tensor,
    ) -> FallDiagnosis:
        """Evaluate non-foot fall criteria.

        Args:
            pelvis_pos_rel: (E, 3) pelvis position relative to env_origin [m]
            pelvis_quat_wxyz: (E, 4) pelvis quaternion in Isaac Lab wxyz convention
            torso_pos_rel: (E, 3) torso_link position relative to env_origin [m]
            non_foot_body_pos_rel: (E, B_nonfoot, 3) positions of non-foot bodies relative to env_origin [m]
        """
        nonfinite = (
            (~torch.isfinite(pelvis_pos_rel).all(dim=-1))
            | (~torch.isfinite(pelvis_quat_wxyz).all(dim=-1))
            | (~torch.isfinite(torso_pos_rel).all(dim=-1))
            | (~torch.isfinite(non_foot_body_pos_rel).all(dim=(-2, -1)))
        )

        # World +z in body frame is R[2, 2] = cos(tilt)
        R = quat_wxyz_to_rotmat(pelvis_quat_wxyz)
        cos_tilt = torch.clamp(R[:, 2, 2], -1.0, 1.0)
        tilt_rad = torch.acos(cos_tilt)

        pelvis_low = (pelvis_pos_rel[:, 2] - self.mud_surface_z) < self.pelvis_min_z_m
        torso_low = (torso_pos_rel[:, 2] - self.mud_surface_z) < self.torso_min_z_m
        bad_ori = tilt_rad > self.max_tilt_rad
        min_nf_z = (non_foot_body_pos_rel[..., 2] - self.mud_surface_z).min(dim=-1).values
        nf_below = min_nf_z < self.non_foot_mud_margin_m

        fallen = nonfinite | pelvis_low | torso_low | bad_ori | nf_below
        return FallDiagnosis(
            fallen=fallen,
            pelvis_too_low=pelvis_low,
            torso_too_low=torso_low,
            bad_orientation=bad_ori,
            non_foot_below_mud=nf_below,
            nonfinite_state=nonfinite,
            tilt_angle_rad=tilt_rad,
            min_non_foot_z_rel_m=min_nf_z,
        )
