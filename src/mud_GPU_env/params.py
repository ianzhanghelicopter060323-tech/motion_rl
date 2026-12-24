"""Frozen Mud Model V1.0 parameter mirrors and foot geometry for GPU batched implementation.

All numerical values strictly mirror `src/muddy_model_CPU_test/params.py` and
`src/muddy_model_CPU_test/e3b_bearing/load_extractor.py` (SI units: m, s, Pa, N, N*m).
No extra scaling, clamping, or hidden rigid support is added.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class MudConstitutiveParams:
    name: str
    direction: str
    water_content_pct: int
    alpha: float          # Pa
    n: float              # dimensionless
    lam: float            # s
    eta_m: float          # Pa*s
    eta_inf: float        # Pa*s
    gdot_c: float         # s^-1
    tau_build: float      # s
    tau_leak: float       # s
    eps: float            # dimensionless
    sigma_Y_table: float  # Pa

    @property
    def sigma_Y_derived(self) -> float:
        return (self.eta_m - self.eta_inf) * self.gdot_c

    def resolve_sigma_Y(self, mode: str = "table") -> float:
        if mode == "table":
            return self.sigma_Y_table
        if mode == "derived":
            return self.sigma_Y_derived
        if mode == "none":
            return 0.0
        raise ValueError(f"Unknown sigma_Y mode: {mode!r}")


@dataclass(frozen=True)
class UnresolvedAssumptions:
    Lc: float = 0.080   # m
    Tr: float = 1.0     # s
    nu: float = 0.02    # s^-1


@dataclass(frozen=True)
class G1SoleGeometry:
    """Official g1_minimal.usd ankle_roll_link/Cube geometry in ankle frame (SI, m)."""
    x_min: float = -0.06563756
    x_max: float = 0.13747166
    y_half: float = 0.03273462
    z_sole: float = -0.034424

    @property
    def length(self) -> float:
        return self.x_max - self.x_min

    @property
    def width(self) -> float:
        return 2.0 * self.y_half

    @property
    def flat_area(self) -> float:
        return self.length * self.width


# Table S1: Vertical intrusion parameters (SI), identical to frozen params.py
TABLE_S1_VERTICAL: Dict[int, MudConstitutiveParams] = {
    25: MudConstitutiveParams(
        name="S1_vertical_W25", direction="vertical", water_content_pct=25,
        alpha=0.024e6, n=0.53, lam=1.9, eta_m=0.067e6, eta_inf=0.014e6,
        gdot_c=0.14, tau_build=0.32, tau_leak=0.17, eps=0.016, sigma_Y_table=0.0071e6,
    ),
    35: MudConstitutiveParams(
        name="S1_vertical_W35", direction="vertical", water_content_pct=35,
        alpha=0.013e6, n=0.20, lam=3.2, eta_m=0.27e6, eta_inf=0.0031e6,
        gdot_c=0.042, tau_build=0.49, tau_leak=0.089, eps=0.054, sigma_Y_table=0.011e6,
    ),
    45: MudConstitutiveParams(
        name="S1_vertical_W45", direction="vertical", water_content_pct=45,
        alpha=0.010e6, n=0.18, lam=2.6, eta_m=0.31e6, eta_inf=0.0026e6,
        gdot_c=0.027, tau_build=0.58, tau_leak=0.052, eps=0.040, sigma_Y_table=0.0086e6,
    ),
}


@dataclass(frozen=True)
class BatchedMudFootConfig:
    """Configuration for E4-style zoned dual-foot mud model.

    Notes on physical & engineering scope:
      - Normal channel per patch: frozen D4-A constitutive model (Mud Model V1.0).
      - `use_viscous_implicit_06kg`: E4 engineering implicit-Euler dashpot approximation
        assuming ~0.6 kg effective ankle mass share per foot; default True to match frozen
        `e4_mujoco/mud_coupling.py`, set False for exact raw D4-A viscous term.
      - Tangential channel: [Bounded Tangential Engineering Control], NOT an unverified
        arbitrary-3D extension of Chen 2026 horizontal line model.
      - Hard-bottom: OFF by default (`hard_bottom_z_m=None`).
    """
    params: MudConstitutiveParams
    assumptions: UnresolvedAssumptions = UnresolvedAssumptions(Lc=0.080, Tr=1.0, nu=0.02)
    sigma_Y_mode: str = "table"
    suction_enabled: bool = True
    use_viscous_implicit_06kg: bool = True
    ankle_eff_mass_kg: float = 0.6
    tangential_control_enabled: bool = True
    mu_tan: float = 0.70
    c_tan_Pa_s_per_m: float = 6000.0
    v_tan_eps: float = 0.02
    hard_bottom_z_m: Optional[float] = None
    hard_k_N_per_m: float = 2.0e5
    hard_c_Ns_per_m: float = 2.0e3
    nx: int = 4
    ny: int = 2
    mud_surface_z: float = 0.0
