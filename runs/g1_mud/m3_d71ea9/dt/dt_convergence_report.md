# M3 Stage 1 Physics Timestep Convergence Report

- **Timestamp (UTC)**: `2026-12-24T12:54:07.414980+00:00`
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
| 5 | 80 | 2021.93 | 0.00 | 107.0985 | 7.957 | 0.62387 | 451.09 |
| 2.5 | 160 | 699.91 | -245.49 | 124.6305 | 6.563 | 0.70200 | 143.54 |
| 1.25 | 320 | 381.14 | 0.00 | 125.3520 | 10.903 | 0.70261 | 21.32 |
| 0.625 | 640 | 369.66 | 0.00 | 125.5328 | 13.956 | 0.70125 | 11.93 |
| 0.3125 | 1280 | 358.25 | 0.00 | 125.5276 | 15.305 | 0.70020 | 7.97 |
| 0.15625 | 2560 | 356.05 | 0.00 | 125.5084 | 15.935 | 0.69964 | 8.05 |
| 0.078125 | 5120 | 355.87 | 0.00 | 125.4970 | 16.292 | 0.69932 | 8.09 |
| 0.039062 | 10240 | 355.70 | 0.00 | 125.4931 | 16.579 | 0.69912 | 8.11 |

## Candidate Convergence Evaluations (vs 2 Consecutive Halved Refs)

| Candidate dt (ms) | Evaluable | Converged | vs Finer-1 (Δsink mm / Δimp% / Δpeak% / Δpz mm) | vs Finer-2 (Δsink mm / Δimp% / Δpeak% / Δpz mm) | Failed Gates |
|---:|---:|---:|---|---|---|
| 5 | True | False | 2.5ms: 1.394 / 14.07% / 188.88% / 78.133 | 1.25ms: 2.946 / 14.56% / 430.49% / 78.740 | `['candidate_last_0p2s_std_le_40N', 'final_pelvis_z_diff_le_2mm', 'impulse_rel_le_2pct', 'peak_rel_le_5pct', 'reference_last_0p2s_std_le_40N', 'sinkage_diff_le_1mm']` |
| 2.5 | True | False | 1.25ms: 4.340 / 0.58% / 83.63% / 0.608 | 0.625ms: 7.393 / 0.72% / 89.34% / 0.752 | `['candidate_last_0p2s_std_le_40N', 'peak_rel_le_5pct', 'sinkage_diff_le_1mm']` |
| 1.25 | True | False | 0.625ms: 3.053 / 0.14% / 3.11% / 1.360 | 0.3125ms: 4.402 / 0.14% / 6.39% / 2.405 | `['final_pelvis_z_diff_le_2mm', 'peak_rel_le_5pct', 'sinkage_diff_le_1mm']` |
| 0.625 | True | False | 0.3125ms: 1.349 / 0.00% / 3.18% / 1.045 | 0.15625ms: 1.979 / 0.02% / 3.82% / 1.611 | `['sinkage_diff_le_1mm']` |
| 0.3125 | True | True | 0.15625ms: 0.630 / 0.02% / 0.62% / 0.566 | 0.078125ms: 0.987 / 0.02% / 0.67% / 0.877 | `[]` |
| 0.15625 | True | True | 0.078125ms: 0.357 / 0.01% / 0.05% / 0.312 | 0.039062ms: 0.644 / 0.01% / 0.10% / 0.512 | `[]` |
| 0.078125 | False | False | - | - | `Fewer than 2 finer reference timesteps available` |
| 0.039062 | False | False | - | - | `Fewer than 2 finer reference timesteps available` |
