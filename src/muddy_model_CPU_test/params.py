"""Parameter definitions for Chen 2026 foot-mud constitutive model (SI units).

All table viscosity headers in Chen 2026 (MPa/s) are dimensionally inconsistent
with Eq. (3a)-(4) and are converted as MPa*s -> Pa*s (*1e6), tagged [Corrected].
Missing paper parameters (Lc, Tr, nu) are kept explicit and tagged [Assumed/Unresolved].
"""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class MudConstitutiveParams:
    name: str
    direction: str  # "vertical" or "horizontal"
    water_content_pct: int
    alpha: float          # Pa (Original MPa * 1e6)
    n: float              # dimensionless (Original)
    lam: float            # s (Original, unit inferred from Eq. 3a)
    eta_m: float          # Pa*s (Corrected: table MPa/s -> MPa*s * 1e6)
    eta_inf: float        # Pa*s (Corrected: table MPa/s -> MPa*s * 1e6)
    gdot_c: float         # s^-1 (Original k_a / k_r)
    tau_build: float      # s (Original)
    tau_leak: float       # s (Original)
    eps: float            # dimensionless (Original)
    sigma_Y_table: float  # Pa (Original table MPa * 1e6)

    @property
    def sigma_Y_derived(self) -> float:
        """Eq. (4): sigma_Y = (eta_m - eta_inf) * gdot_c [Derived]."""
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
class FootGeometry:
    """Chen 2026 flat foot (80 x 65 x 26 mm). S1 convention: L along y, W along x."""
    L: float = 0.080
    W: float = 0.065
    h_F: float = 0.026

    @property
    def area(self) -> float:
        return self.L * self.W


@dataclass(frozen=True)
class UnresolvedAssumptions:
    """Explicitly tracked parameters missing from Chen 2026 arXiv v1 [Assumed]."""
    Lc: float = 0.080   # m (Assumed for synthetic E1 benchmark)
    Tr: float = 1.0     # s (Assumed: k_a = 1 / Tr, k_r = 1 / (Tr * gdot_c))
    nu: float = 0.02    # s^-1 (Assumed gate width)


# Table S1: Vertical intrusion parameters (SI)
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

# Table S2: Horizontal intrusion parameters (SI)
# Note: W=25% has 10.73x sigma_Y mismatch (table 13 kPa vs derived 139.5 kPa)
# and n=0.12 conflicts with Fig. 8(b) scatter ratio; kept as original table values.
TABLE_S2_HORIZONTAL: Dict[int, MudConstitutiveParams] = {
    25: MudConstitutiveParams(
        name="S2_horizontal_W25", direction="horizontal", water_content_pct=25,
        alpha=0.018e6, n=0.12, lam=1.8, eta_m=0.46e6, eta_inf=0.010e6,
        gdot_c=0.31, tau_build=0.63, tau_leak=0.99, eps=0.027, sigma_Y_table=0.013e6,
    ),
    35: MudConstitutiveParams(
        name="S2_horizontal_W35", direction="horizontal", water_content_pct=35,
        alpha=0.011e6, n=0.32, lam=17.0, eta_m=0.41e6, eta_inf=0.021e6,
        gdot_c=0.019, tau_build=0.25, tau_leak=0.67, eps=0.14, sigma_Y_table=0.0094e6,
    ),
    45: MudConstitutiveParams(
        name="S2_horizontal_W45", direction="horizontal", water_content_pct=45,
        alpha=0.0078e6, n=0.95, lam=8.7, eta_m=0.63e6, eta_inf=0.065e6,
        gdot_c=0.028, tau_build=0.21, tau_leak=0.022, eps=0.12, sigma_Y_table=0.0061e6,
    ),
}
