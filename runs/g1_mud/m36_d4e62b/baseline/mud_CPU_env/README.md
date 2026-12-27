# M3.5 CPU Decoupled Mud-Viscosity & Step-Size Sensitivity Suite (`src/mud_CPU_env`)

Self-contained CPU-only package for Experiment M3.5 Phase 1 (Experiments **A, B, C, E**).
Uses frozen Mud Model V1.0 (`W25` raw D4-A `ScalarMudChannel`, `Lc=0.080 m`, `Tr=1.0 s`, `nu=0.02 s^-1`, `sigma_Y_mode="table"`) and official `G1SoleGeometry` (`4x2 = 8` patches, `flat_area = 0.013297407 m^2`) without modifying any existing code, trajectories, or policies.

## Physics, Geometry, and Algorithm Contract

1. **No 0.6 kg approximation as raw model**: All experiments use the exact raw D4-A linear viscous term `sigma_visc = eta_inf * (u / Lc)`. The E4/E5 `0.6 kg` viscous scaling (`use_viscous_implicit_06kg`) is **never** used.
2. **Gravity counted once**: External downward vertical load `F_load(t)` already represents the total vertical load; no separate `+m*g` term is added.
3. **Sole-center reference and generalized lever arms (C)**:
   - Reference point is the sole geometric center `(x_c, 0, z_sole)` where `x_c = 0.5 * (x_min + x_max) = +0.03591705 m` in `ankle_roll_link` frame.
   - The `4x2 = 8` patch offsets `(dx_i, dy_i)` are point-symmetric about `(0, 0)`, each with area `dA = flat_area / 8 = 0.0016621759 m^2`.
   - Generalized coordinates `q = [z_c, theta, phi]^T` (`z_c` downward positive; `theta` pitch `+` = toe down; `phi` roll `+` = right edge down).
   - Patch signed depth: `d_raw_i = z_c + sin(theta)*dx_i - cos(theta)*sin(phi)*dy_i`.
   - Exact Jacobian `J_i = [1, cos(theta)*dx_i + sin(theta)*sin(phi)*dy_i, -cos(theta)*cos(phi)*dy_i]`, `u_i = J_i @ v`.
   - Exact virtual-work mud generalized force: `Q_mud = -J^T @ f_mud`.
   - Inertia matrix `M = diag(32.23893 kg, 0.008 kg*m^2, 0.004 kg*m^2)`; ankle PD (`K=20 N*m/rad, C=2 N*m*s/rad`) is integrated identically on the LHS in both integrators.
4. **Explicit vs Coupled Semi-Implicit (Experiment E)**:
   - Constitutive law is identical and unmodified in both integrators.
   - `explicit_viscous`: mud linear viscous damping `D_mud @ v_k` is evaluated explicitly on the RHS.
   - `semi_implicit_viscous`: ONLY the mud linear viscous matrix `D_mud = J^T diag(c_eff) J` (or scalar `c_mud` in 1-DOF) is moved to the LHS (`A = A_base + h * D_mud`).
   - Instability is **never masked**: no silent angle clipping or surface velocity clamping; blowups, non-finite values, and unphysical flips (`|angle| > 90 deg`) are flagged and rejected by gates.
5. **Small-mass stress test (Experiment B)**:
   - `b_g1_mass`: `m = 32.23893 kg` (G1 whole-body mass reference).
   - `b_small_mass_stress`: `m = 0.60 kg` — explicitly a stiff-damping stress test probing `h*c/m` (up to ~19.4 at `5 ms`) and explicit oscillation, **not** a whole-body equivalent mass.

## Pre-Declared Engineering Gates

Evaluated on `dt_ms in {5, 2.5, 1.25, 0.625, 0.3125, 0.15625, 0.078125}` ms (`T = 0.40 s`) against **both** `h/2` and `h/4` (strict halving ratios `2.0` and `4.0`, rejecting skipped levels and invalid/diverged runs):
- `|max_sinkage(h) - max_sinkage(ref)| <= 1.0 mm`
- `|peak_F(h) - peak_F(ref)| / |peak_F(ref)| <= 5.0%`
- `|net_impulse(h) - net_impulse(ref)| / denom <= 2.0%` (where `denom = |net_impulse(ref)|`, or `total_abs_impulse(ref)` with `net_impulse_near_zero=True` whenever `|net_impulse(ref)| < 1.0 N*s`)
- Pitch/roll angles and negative impulse are reported separately alongside every gate row.

## Reproducible Commands

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Run full unit test suite (ABCE + Phase D MuJoCo)
/home/ian/.cache/m35-ace25f/bin/python -m unittest discover -s src/mud_CPU_env/tests -v

# Run M3.5 Phase 1 A/B/C/E suite (momentum-closed step-applied forces, strict JSON)
/home/ian/.cache/m35-ace25f/bin/python -m mud_CPU_env.run_m35_abce --output-dir runs/g1_mud/m35_ace25f/agy_r2

# Run M3.5 Phase D CPU MuJoCo cross-diagnosis (D0 / D1 / D2)
/home/ian/.cache/m35-ace25f/bin/python -m mud_CPU_env.run_m35_d --output-dir runs/g1_mud/m35_ace25f/agy_d1
```

## Phase D Notes (MuJoCo vs Isaac Lab)

- Experiment D runs on `g1_minimal_mud_noground.xml` (no rigid ground collision, no hard bottom) using the exact M3 initial state from `runs/g1_mud/m3_d71ea9/mud_final/control_steps.npz` (`base_vel = 0`, `cmd = [1, 0, 0]`) and raw W25 D4-A (`use_viscous_implicit_06kg=False`, CPU float64, applied once per physics substep at body COM `xipos` via `xfrc_applied`).
- MuJoCo (`implicitfast`, double precision, joint-space actuators) differs from Isaac Lab (PhysX TGS, float32, articulation drives); Experiment D is strictly a decoupled cross-diagnosis and does **not** substitute for Isaac Lab 4090 re-verification.

## Unverified Items

- **Isaac Lab 4090 re-verification**: Not run in this local CPU-only phase.
- **Experiment F**: Out of scope per task brief.
