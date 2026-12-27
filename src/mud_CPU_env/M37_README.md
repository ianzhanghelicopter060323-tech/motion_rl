# M3.7 Whole-Body Semi-Implicit Viscous Coupling & MuJoCo Continuous-Motion Verification

Standalone CPU `float64` multi-step MuJoCo (`implicitfast`, 3.3.7) verification suite comparing:
- **EX**: Raw explicit W25 D4-A viscous force
- **EQ06**: E4/E5 `0.6 kg` engineering viscous approximation (control only)
- **WB**: Whole-body coupled semi-implicit linear viscous solver (`m36_solver.solve_whole_body_viscous_step`)

## Coupling Method & Accounting (`m37_coupling.py`)

1. **Exact normal force decomposition**: At each frozen step-start configuration `(q_k, v_k)`, D4-A channels advance **once** per physics substep to obtain `in_mud = in_contact & (d > 0)`, bearing `sigma_b`, thixotropic history `q`, and gated suction `sig_s`. Normal force splits cleanly into `f_n_nonvisc = dA*(sigma_b + q + sig_s)` and `-c * (J_z @ v)` with `c_i = dA * eta_inf / Lc` iff `in_mud_i` else `0`. Verified against EX to `< 1e-12 N`.
2. **Cloned free-step predictor + exact `implicitfast` damping accounting**:
   - On an isolated clone `data_pred` (never mutating real `data` or D4-A history), apply `f_n_nonvisc + f_tan_est` (+ external pelvis wrench if present) and run one `mj_step(model, data_pred)` -> `v_free`.
   - Exact `implicitfast` diagonal damping: `D_imp = diag(model.dof_damping) + diag(act_kd_by_dof)`, `A_pd_extra = h * D_imp`, `M_eff = M + A_pd_extra`.
   - Equivalent non-viscous generalized force: `Q_other = (M_eff @ v_free - M @ v_k) / h` (encodes gravity, bias, passive, explicit PD, non-viscous mud, and tangential forces without double-counting implicit PD).
   - Call `solve_whole_body_viscous_step(M, v_k, h, J_z, c, Q_other, A_pd_extra=A_pd_extra)` -> `v_pred`, `f_n_visc_wb = -c * (J_z @ v_pred)`.
   - Recompute tangential engineering force `f_tan_wb` from corrected `f_n_wb = f_n_nonvisc + f_n_visc_wb` in a bounded predictor-corrector loop (`max_pc_iters=10`, `tol=1e-4 N`).
3. **Single real engine step**: Apply final `(f_n_wb, f_tan_wb)` about true body COM `xipos` to real `data.xfrc_applied` **once** and call `mj_step(model, data)` **once** -> `v_actual`. Never overwrite `data.qvel` with `v_pred`; log `|v_pred - v_actual|` and `|f_n_visc_wb - (-c J_z v_actual)|` at every substep.

## Reproducible Commands

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
V=/home/ian/.cache/m35-ace25f/bin/python

# 1. Run full unit test suite (M3.5 + M3.6 + M3.7 = 25 tests)
$V -m unittest discover -s src/mud_CPU_env/tests -v

# 2. Quick smoke verification (< 30 s)
$V -m mud_CPU_env.run_m37 --mode quick --output-dir runs/g1_mud/m37_7e5062/quick_check

# 3. Full M3.7 A-H matrix
$V -m mud_CPU_env.run_m37 --mode full --output-dir runs/g1_mud/m37_7e5062/r01

# 4. Closing frozen SHA-256 verification (42 items)
sha256sum -c /home/ian/whisper_ws/handoff/docs/snapshot_motion-rl-m37-20261225-152858-7e5062/inputs.sha256
```

## M3.7-R Supplementary Verification Suite (R1–R6)

New modules under `src/mud_CPU_env/`:
- `m37r_events.py`: Hysteresis cycle/event state machine (fall exclusion at `pelvis_z < 0.35 m`, D4-A history release check `q=0, s=0, xi=1`), Experiment G Phase 1/2/3 split, Experiment C single-foot vs full-window split.
- `m37r_r4_limits.py`: Same-state joint-limit ON vs OFF controlled comparison on Experiment G (`WB 0.625 ms`).
- `m37r_experiments.py` / `m37r_plots.py` / `run_m37r.py`: Full R1–R6 runner and 3-figure zero-dependency SVG generator.
- `tests/test_m37r_gates_and_events.py`: Negative gate tests (R1) and event state-machine unit tests (R2).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
V=/home/ian/.cache/m35-ace25f/bin/python

# 1. Full unit test suite (M3.5 + M3.6 + M3.7 + M3.7-R = 32 tests)
$V -m unittest discover -s src/mud_CPU_env/tests -v

# 2. Quick M3.7-R smoke check (~60 s)
$V -m mud_CPU_env.run_m37r --mode quick --output-dir runs/g1_mud/m37r_5ae0f2/quick_check

# 3. Full M3.7-R R1-R6 suite
$V -m mud_CPU_env.run_m37r --mode full --output-dir runs/g1_mud/m37r_5ae0f2/r01

# 4. Closing read-only SHA-256 verification (196 items)
sha256sum -c /home/ian/whisper_ws/handoff/docs/snapshot_motion-rl-m37r-20261225-191254-5ae0f2/readonly.sha256
```
