# M3.6 Whole-Body Semi-Implicit Linear Viscous Solver (`src/mud_CPU_env/m36_*`)

Standalone CPU `float64` single-step coupled whole-body semi-implicit viscous solver and G1 (`nv = 43`, `16` sole patches) verification suite (M3.6 A–F). Does **not** enter M3.7 closed-loop time integration and does **not** modify any existing M3.5 or frozen Mud Model V1.0 files.

## Equation & Sign Conventions

Given frozen step-start configuration `(M, v, h, J, c, Q_other)` and optional symmetric PSD `A_pd_extra`:

```text
(M + A_pd_extra + h * J^T diag(c) J) v1 = M v + h Q_other
```

- Solved via pure `float64` Cholesky factorization (`L L^T v1 = rhs`) — **no explicit matrix inversion**, **no 0.6 kg scaling**, **no force clipping**.
- Patch viscous force acting **on** patches along the `J` projection axis: `f_visc = -c * (J @ v1)`.
  - In MuJoCo world `+z` convention (`J_z = d(r_w_z)/dq`): downward motion (`J_z v1 < 0`) yields upward resisting force `f_visc > 0`.
  - In M3.5 C downward `+d` convention (`J_d = d(d)/dq`): downward motion (`J_d v1 > 0`) yields upward resisting force `f_visc < 0` in `-d`.
- Generalized viscous force: `Q_visc = J^T @ f_visc = -(J^T C J) v1`.
- Extra implicit PD generalized force (when `A_pd_extra` is provided): `Q_pd_implicit = -(A_pd_extra @ v1) / h`.
- Discrete momentum balance: `M (v1 - v) - h (Q_other + Q_pd_implicit + Q_visc) = 0`.

## Responsibility Boundaries & Counterexamples

- **Caller responsibilities**: assemble non-viscous mud terms (bearing `sigma_b`, thixotropy `q`, gated suction `H*s`), external loads, gravity/Coriolis bias (`-qfrc_bias`), explicit PD part (`K*(q_ref - q)`), and perform position/state integration (`q -> q1`, channel `(xi, q, s)` updates) in the host physics engine.
- **No double-counting**: when passing `A_pd_extra` (e.g., `h*C_pd + h^2*K_pd`), caller must **not** also include `-C_pd*v` inside `Q_other`.
- **Single-step scope & M3.7 alignment**: freezing `(M, J, c)` at step start does not model intra-step contact entry/exit or nonlinear bearing/suction stiffness. The depth mask `d_i > 0` in `extract_g1_linearization` is a **geometric step-start mask only**; in M3.7 multi-step integration, the viscous active mask must be aligned with D4-A's active contact mask (`in_contact & (d > 0)`) without double-updating internal D4-A channel history `(xi, q, s)`.
- **Energy boundary (counterexample)**: kinetic energy is guaranteed non-increasing (`T1 <= T0`) only for pure viscous damping (`Q_other = 0`, `A_pd_extra = None`); when `Q_other != 0`, external work can exceed viscous dissipation and increase kinetic energy.
- **Discrete vs continuous**: single-step backward Euler matches `(m*v0 + h*F)/(m + h*c)` to machine precision (`< 1e-13`), which differs from the continuous-time exponential ODE solution by `O(h)`.

## Reproducible Commands

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
V=/home/ian/.cache/m35-ace25f/bin/python

# Run full unit test suite (M3.5 + M3.6)
$V -m unittest discover -s src/mud_CPU_env/tests -v

# Run M3.6 A-F verification suite (returns exit code 0 iff all gates pass)
$V -m mud_CPU_env.run_m36 --output-dir runs/g1_mud/m36_d4e62b/agy_r1

# Verify frozen baselines & M3.5 hashes remain untouched
sha256sum -c runs/g1_mud/m36_d4e62b/baseline/baseline.sha256 runs/g1_mud/m36_d4e62b/baseline/final_code.sha256
```
