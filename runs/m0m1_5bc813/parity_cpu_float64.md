# M1 Batched PyTorch Mud Model Parity Report

- **Timestamp (UTC)**: `2026-12-24T10:50:49.297308+00:00`
- **Device / Dtype**: `cpu` / `float64`
- **PyTorch**: `2.7.0+cpu` (CUDA available: `False`)
- **Overall Passed**: `True`
- **Hot-Path Purity (no loops / no host round-trips)**: `True`

## Fixed A Priori Tolerances

| Quantity | atol | rtol |
|---|---:|---:|
| `stress_Pa` | `1.00e-09` | `1.00e-11` |
| `dimensionless` | `1.00e-12` | `1.00e-12` |
| `force_N` | `1.00e-09` | `1.00e-11` |
| `torque_Nm` | `1.00e-10` | `1.00e-11` |
| `impulse_Ns` | `1.00e-10` | `1.00e-11` |
| `depth_m` | `1.00e-12` | `1.00e-12` |
| `area_m2` | `1.00e-12` | `1.00e-12` |

## Line A: Exact Vertical D4-A (`core.py::ScalarMudChannel`)

| Water | Passed | max|Δσ_tot| (Pa) | max|ΔFz| (N) | max|Δξ| | max|Δq| (Pa) | max|Δs| (Pa) | |ΔJ_z| (N·s) | Event Mismatches |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| W25 | True | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | `{'in_contact': 0, 'suction_active': 0, 'released': 0, 'reversal': 0}` |
| W35 | True | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 2.842e-14 | 0.000e+00 | `{'in_contact': 0, 'suction_active': 0, 'released': 0, 'reversal': 0}` |
| W45 | True | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000e+00 | `{'in_contact': 0, 'suction_active': 0, 'released': 0, 'reversal': 0}` |

## Line B: Dual-Foot 4x2 E4 Engineering Model (`e4_mujoco/mud_coupling.py::ZonedMudFoot`)

| Scenario | Passed | max|ΔF| (N) | max|Δτ| (N·m) | max|ΔF_mud_z| (N) | max|ΔF_suc_z| (N) | max|ΔJ| (N·s) |
|---|---:|---:|---:|---:|---:|---:|
| `vertical_cycle` | True | 5.684e-14 | 2.665e-15 | 5.684e-14 | 1.421e-14 | 0.000e+00 |
| `tilted_eccentric` | True | 5.684e-14 | 3.331e-15 | 5.684e-14 | 7.105e-15 | 3.553e-15 |
| `tangential_slip` | True | 5.684e-14 | 2.665e-15 | 2.842e-14 | 0.000e+00 | 0.000e+00 |
| `yaw_and_spin` | True | 5.684e-14 | 2.665e-15 | 5.684e-14 | 7.105e-15 | 0.000e+00 |
| `mirror_symmetry` | True | 8.527e-14 | 2.665e-15 | 8.527e-14 | 8.882e-15 | 3.553e-15 |

- **Multi-env Isolation & Partial Reset**: passed=`True`, reset_state_clean=`True`, max|ΔF|=`5.684e-14` N, max|Δτ|=`2.220e-15` N·m
- **Diagnostic (0.6 kg implicit vs raw D4-A viscous)**: peak Fz `284.4306` vs `986.7149` N, impulse `94.013973` vs `146.239138` N·s

## Unverified Scope

- CUDA float32 execution not run in this invocation (run with `--device cuda --dtype float32` on a CUDA-enabled PyTorch host).
- Isaac Lab / PhysX live external force injection, substep timing, and closed-loop G1 policy rollout (deferred to M2/M3).
- 0.6 kg equivalent ankle damping approximation validity in Isaac Lab closed-loop dynamics (must be verified in M2).
- Arbitrary 3D horizontal turning mud constitutive law (only bounded tangential engineering control is implemented).
