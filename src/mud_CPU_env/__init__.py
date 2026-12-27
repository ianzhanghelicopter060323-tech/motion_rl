"""M3.5 CPU decoupled mud-viscosity and step-size sensitivity study package.

Provides reproducible CPU-only experiments (A, B, C, E) using frozen Mud Model V1.0
(W25 raw D4-A) without modifying any existing code, trajectories, or policies.
"""

from .metrics import (
    DEFAULT_DT_MS,
    ENGINEERING_GATES,
    GateComparison,
    RunMetrics,
    evaluate_dt_sweep,
)

__all__ = [
    "DEFAULT_DT_MS",
    "ENGINEERING_GATES",
    "GateComparison",
    "RunMetrics",
    "evaluate_dt_sweep",
]
