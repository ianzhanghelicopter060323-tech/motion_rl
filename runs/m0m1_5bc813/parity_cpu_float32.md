# M1 Batched PyTorch Mud Model Parity Report

- **Timestamp (UTC)**: `2026-12-24T10:50:53.635688+00:00`
- **Device / Dtype**: `cpu` / `float32`
- **PyTorch**: `2.7.0+cpu` (CUDA available: `False`)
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
| W25 | True | 7.867e-03 | 4.091e-05 | 2.398e-07 | 6.044e-03 | 6.909e-04 | 4.158e-06 | `{'in_contact': 0, 'suction_active': 0, 'released': 0, 'reversal': 0}` |
| W35 | True | 3.159e-03 | 1.643e-05 | 1.350e-07 | 2.603e-03 | 5.844e-04 | 3.530e-06 | `{'in_contact': 0, 'suction_active': 0, 'released': 0, 'reversal': 0}` |
| W45 | True | 2.736e-03 | 1.423e-05 | 1.388e-07 | 1.540e-03 | 2.829e-04 | 1.501e-06 | `{'in_contact': 0, 'suction_active': 0, 'released': 0, 'reversal': 0}` |

## Line B: Dual-Foot 4x2 E4 Engineering Model (`e4_mujoco/mud_coupling.py::ZonedMudFoot`)

| Scenario | Passed | max|ΔF| (N) | max|Δτ| (N·m) | max|ΔF_mud_z| (N) | max|ΔF_suc_z| (N) | max|ΔJ| (N·s) |
|---|---:|---:|---:|---:|---:|---:|
| `vertical_cycle` | True | 1.177e-04 | 1.777e-06 | 1.168e-04 | 1.351e-05 | 2.528e-05 |
| `tilted_eccentric` | True | 7.847e-05 | 2.039e-06 | 7.847e-05 | 5.515e-06 | 6.675e-06 |
| `tangential_slip` | True | 7.296e-05 | 2.247e-06 | 8.822e-05 | 0.000e+00 | 7.429e-06 |
| `yaw_and_spin` | True | 3.191e-05 | 1.592e-06 | 3.904e-05 | 4.415e-06 | 2.690e-06 |
| `mirror_symmetry` | True | 3.571e-05 | 1.145e-06 | 3.652e-05 | 3.802e-06 | 2.595e-06 |

- **Multi-env Isolation & Partial Reset**: passed=`True`, reset_state_clean=`True`, max|ΔF|=`3.052e-05` N, max|Δτ|=`9.537e-07` N·m
- **Diagnostic (0.6 kg implicit vs raw D4-A viscous)**: peak Fz `284.4305` vs `986.7149` N, impulse `94.013954` vs `146.239123` N·s

## Unverified Scope

- CUDA float32 execution not run in this invocation (run with `--device cuda --dtype float32` on a CUDA-enabled PyTorch host).
- Isaac Lab / PhysX live external force injection, substep timing, and closed-loop G1 policy rollout (deferred to M2/M3).
- 0.6 kg equivalent ankle damping approximation validity in Isaac Lab closed-loop dynamics (must be verified in M2).
- Arbitrary 3D horizontal turning mud constitutive law (only bounded tangential engineering control is implemented).
