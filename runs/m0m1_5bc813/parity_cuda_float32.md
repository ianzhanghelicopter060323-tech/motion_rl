# M1 Batched PyTorch Mud Model Parity Report

- **Timestamp (UTC)**: `2026-12-24T10:53:01.112838+00:00`
- **Device / Dtype**: `cuda` / `float32`
- **PyTorch**: `2.7.0+cu128` (CUDA available: `True`)
- **Overall Passed**: `True`
- **Hot-Path Purity (no loops / no host round-trips)**: `True`

## Fixed A Priori Tolerances

| Quantity | atol | rtol |
|---|---:|---:|
| `stress_Pa` | `1.00e-01` | `5.00e-04` |
| `dimensionless` | `5.00e-05` | `5.00e-05` |
| `force_N` | `5.00e-03` | `5.00e-04` |
| `torque_Nm` | `5.00e-04` | `5.00e-04` |
| `impulse_Ns` | `5.00e-04` | `5.00e-04` |
| `depth_m` | `1.00e-06` | `1.00e-05` |
| `area_m2` | `1.00e-07` | `1.00e-05` |

## Line A: Exact Vertical D4-A (`core.py::ScalarMudChannel`)

| Water | Passed | max|Δσ_tot| (Pa) | max|ΔFz| (N) | max|Δξ| | max|Δq| (Pa) | max|Δs| (Pa) | |ΔJ_z| (N·s) | Event Mismatches |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| W25 | True | 1.689e-02 | 8.783e-05 | 2.966e-07 | 9.204e-03 | 4.468e-04 | 1.415e-05 | `{'in_contact': 0, 'suction_active': 0, 'released': 0, 'reversal': 0}` |
| W35 | True | 6.728e-03 | 3.498e-05 | 4.015e-07 | 5.827e-03 | 5.844e-04 | 8.392e-06 | `{'in_contact': 0, 'suction_active': 0, 'released': 0, 'reversal': 0}` |
| W45 | True | 5.261e-03 | 2.736e-05 | 3.593e-07 | 4.593e-03 | 2.829e-04 | 6.243e-06 | `{'in_contact': 0, 'suction_active': 0, 'released': 0, 'reversal': 0}` |

## Line B: Dual-Foot 4x2 E4 Engineering Model (`e4_mujoco/mud_coupling.py::ZonedMudFoot`)

| Scenario | Passed | max|ΔF| (N) | max|Δτ| (N·m) | max|ΔF_mud_z| (N) | max|ΔF_suc_z| (N) | max|ΔJ| (N·s) |
|---|---:|---:|---:|---:|---:|---:|
| `vertical_cycle` | True | 1.426e-04 | 2.455e-06 | 1.426e-04 | 6.657e-06 | 3.186e-05 |
| `tilted_eccentric` | True | 9.404e-05 | 2.340e-06 | 1.017e-04 | 3.056e-06 | 1.160e-05 |
| `tangential_slip` | True | 7.963e-05 | 2.612e-06 | 7.963e-05 | 0.000e+00 | 8.708e-06 |
| `yaw_and_spin` | True | 4.217e-05 | 1.914e-06 | 4.217e-05 | 4.563e-06 | 4.844e-06 |
| `mirror_symmetry` | True | 4.431e-05 | 1.442e-06 | 4.431e-05 | 3.224e-06 | 3.279e-06 |

- **Multi-env Isolation & Partial Reset**: passed=`True`, reset_state_clean=`True`, max|ΔF|=`0.000e+00` N, max|Δτ|=`0.000e+00` N·m
- **Diagnostic (0.6 kg implicit vs raw D4-A viscous)**: peak Fz `284.4306` vs `986.7149` N, impulse `94.014003` vs `146.239169` N·s

## Unverified Scope

- Isaac Lab / PhysX live external force injection, substep timing, and closed-loop G1 policy rollout (deferred to M2/M3).
- 0.6 kg equivalent ankle damping approximation validity in Isaac Lab closed-loop dynamics (must be verified in M2).
- Arbitrary 3D horizontal turning mud constitutive law (only bounded tangential engineering control is implemented).
