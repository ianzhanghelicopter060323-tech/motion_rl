# M3 Stage 1 Physics Timestep Convergence Report

- **Timestamp (UTC)**: `2026-12-24T12:49:35.405759+00:00`
- **Overall Converged (2 consecutive finer refs)**: `False`
- **Recommended Coarsest Converged dt (ms)**: `None`

## Fixed Engineering Thresholds

- Max sinkage diff <= `1.0 mm`
- Impulse rel diff <= `2.0%`
- Peak force rel diff <= `5.0%`
- Final pelvis z diff <= `2.0 mm`
- Candidate last-0.2 s Fz std <= `40.0 N`

## Series Summary (Coarse -> Fine)

| dt (ms) | Steps | Peak Fz (N) | Min Fz (N) | Impulse (N·s) | Max Sinkage (mm) | Final Pelvis z (m) | Last-0.2s Std (N) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3125 | 1280 | 358.26 | 0.00 | 125.5275 | 15.306 | 0.70020 | 8.03 |
| 0.15625 | 2560 | 356.05 | 0.00 | 125.5085 | 15.935 | 0.69964 | 8.07 |

## Candidate Convergence Evaluations (vs 2 Consecutive Finer Refs)

| Candidate dt (ms) | Evaluable | Converged | vs Finer-1 (Δsink mm / Δimp% / Δpeak% / Δpz mm) | vs Finer-2 (Δsink mm / Δimp% / Δpeak% / Δpz mm) | Failed Gates |
|---:|---:|---:|---|---|---|
| 0.3125 | False | False | - | - | `Fewer than 2 finer reference timesteps available` |
| 0.15625 | False | False | - | - | `Fewer than 2 finer reference timesteps available` |
