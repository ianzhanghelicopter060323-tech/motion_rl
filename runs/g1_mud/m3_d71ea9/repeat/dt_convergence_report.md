# M3 Stage 1 Physics Timestep Convergence Report

- **Timestamp (UTC)**: `2026-12-24T12:52:50.292151+00:00`
- **Config Signature**: `{'viscous_mode': 'raw_d4a', 'mud_dtype': 'float32', 'water_content_pct': 25, 'solver_pos_iters': None, 'solver_vel_iters': None}`
- **Overall Converged (2 consecutive halved refs)**: `True`
- **Recommended Coarsest Converged dt (ms)**: `0.3125`

## Fixed Engineering Thresholds

- Max sinkage diff <= `1.0 mm`
- Impulse rel diff <= `2.0%`
- Peak force rel diff <= `5.0%`
- Final pelvis z diff <= `2.0 mm`
- Last-0.20 s (exact `0.20/dt` samples) Fz std <= `40.0 N` (candidate & both refs)

## Series Summary (Coarse -> Fine)

| dt (ms) | Steps | Peak Fz (N) | Min Fz (N) | Impulse (N·s) | Max Sinkage (mm) | Final Pelvis z (m) | Last-0.2s Std (N) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3125 | 1280 | 358.25 | 0.00 | 125.5276 | 15.305 | 0.70020 | 7.97 |
| 0.15625 | 2560 | 356.05 | 0.00 | 125.5084 | 15.935 | 0.69964 | 8.05 |
| 0.078125 | 5120 | 355.87 | 0.00 | 125.4970 | 16.292 | 0.69932 | 8.09 |

## Candidate Convergence Evaluations (vs 2 Consecutive Halved Refs)

| Candidate dt (ms) | Evaluable | Converged | vs Finer-1 (Δsink mm / Δimp% / Δpeak% / Δpz mm) | vs Finer-2 (Δsink mm / Δimp% / Δpeak% / Δpz mm) | Failed Gates |
|---:|---:|---:|---|---|---|
| 0.3125 | True | True | 0.15625ms: 0.630 / 0.02% / 0.62% / 0.566 | 0.078125ms: 0.987 / 0.02% / 0.67% / 0.877 | `[]` |
| 0.15625 | False | False | - | - | `Fewer than 2 finer reference timesteps available` |
| 0.078125 | False | False | - | - | `Fewer than 2 finer reference timesteps available` |
