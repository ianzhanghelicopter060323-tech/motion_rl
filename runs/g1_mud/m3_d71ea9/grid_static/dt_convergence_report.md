# M3 Stage 1 Physics Timestep Convergence Report

- **Timestamp (UTC)**: `2026-12-24T13:28:46.547212+00:00`
- **Config Signature**: `{'viscous_mode': 'raw_d4a', 'mud_dtype': 'float32', 'water_content_pct': 25, 'solver_pos_iters': None, 'solver_vel_iters': None}`
- **Overall Converged (2 consecutive halved refs)**: `True`
- **Recommended Coarsest Converged dt (ms)**: `0.1`

## Fixed Engineering Thresholds

- Max sinkage diff <= `1.0 mm`
- Impulse rel diff <= `2.0%`
- Peak force rel diff <= `5.0%`
- Final pelvis z diff <= `2.0 mm`
- Last-0.20 s (exact `0.20/dt` samples) Fz std <= `40.0 N` (candidate & both refs)

## Series Summary (Coarse -> Fine)

| dt (ms) | Steps | Peak Fz (N) | Min Fz (N) | Impulse (N·s) | Max Sinkage (mm) | Final Pelvis z (m) | Last-0.2s Std (N) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 4000 | 355.93 | 0.00 | 125.5009 | 16.190 | 0.69942 | 8.08 |
| 0.05 | 8000 | 355.77 | 0.00 | 125.4929 | 16.539 | 0.69916 | 8.11 |
| 0.025 | 16000 | 355.64 | 0.00 | 125.5014 | 16.893 | 0.69897 | 8.10 |

## Candidate Convergence Evaluations (vs 2 Consecutive Halved Refs)

| Candidate dt (ms) | Evaluable | Converged | vs Finer-1 (Δsink mm / Δimp% / Δpeak% / Δpz mm) | vs Finer-2 (Δsink mm / Δimp% / Δpeak% / Δpz mm) | Failed Gates |
|---:|---:|---:|---|---|---|
| 0.1 | True | True | 0.05ms: 0.349 / 0.01% / 0.04% / 0.257 | 0.025ms: 0.702 / 0.00% / 0.08% / 0.444 | `[]` |
| 0.05 | False | False | - | - | `Fewer than 2 finer reference timesteps available` |
| 0.025 | False | False | - | - | `Fewer than 2 finer reference timesteps available` |
