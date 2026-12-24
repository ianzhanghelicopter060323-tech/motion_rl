# `src/mud_GPU_env` (M0 & M1)

Independent GPU/PyTorch mud-environment utilities and batched foot-mud models for Unitree G1, strictly adhering to frozen **Mud Model V1.0** (`src/muddy_model_CPU_test/mud_model_v1.sha256`).

## Coordinate, Quaternion & Interface Conventions

- **World frame**: right-handed Cartesian, `+z` up; virtual mud surface at `z = mud_surface_z` (default `0.0 m`).
- **Immersion & intrusion signs**:
  - Depth `d = max(0, mud_surface_z - r_w_z) >= 0` [m] (downward positive).
  - Vertical intrusion velocity `u = -v_w_z` [m/s] (downward positive; `u > 0` push, `u < 0` retract).
- **Units**: SI (`m`, `s`, `Pa`, `N`, `N*m`, `kg`).
- **Quaternions**: Isaac Lab convention `wxyz` (`[w, x, y, z]`), normalized internally in `quat_wxyz_to_rotmat`.
- **Dual-foot patch layout**: `(num_envs, 2, nx*ny)` with `2 = [left_foot, right_foot]` and default `4 x 2 = 8` patches/foot matching `e4_mujoco/mud_coupling.py::ZonedMudFoot` (`indexing="ij"` over official `g1_minimal.usd` `G1SoleGeometry`).
- **Torque reference**: `tau_total_w` is computed about `foot_com_pos_w` (`sum_p (r_w - foot_com_pos_w) x f_patch`).
- **Two strictly separated physical lines**:
  1. `BatchedScalarMudChannel` (`batched_d4a.py`): exact D4-A vertical constitutive channel matching `core.py::ScalarMudChannel`.
  2. `BatchedDualFootMudModel` (`batched_foot.py`): E4 4x2 zoned engineering model matching `e4_mujoco/mud_coupling.py::ZonedMudFoot`, explicitly separating:
     - `use_viscous_implicit_06kg` (default `True` for E4 parity; set `False` for raw D4-A viscous term in M2 verification),
     - `tangential_control_enabled` (`[Bounded Tangential Engineering Control]`, NOT an unverified arbitrary-3D extension of Chen 2026 horizontal line model),
     - `hard_bottom_z_m` (OFF by default, `None`).

## Exact Commands

### M0: Preflight & Rigid-Ground G1 Replay

```bash
# 1. Server preflight (GPU-agnostic, compatible with lets_go.sh)
bash lets_go.sh -- bash script/check_g1_mud.sh --mode preflight --isaac-preflight --strict

# 2. Single-env rigid replay (exp09 model_699.pt)
bash lets_go.sh -- bash script/check_g1_mud.sh --mode replay \
  --checkpoint <path/to/model_699.pt> \
  --output-dir runs/g1_mud/m0_exp09_single \
  --stage single \
  --ref-dir runs/muddy_model_CPU_results/E1_E5/E3a_server_loads/exp09_m699

# 3. 4-env seed42 8s 1.0 m/s baseline, then full 0.5/1.0/2.0 m/s
bash lets_go.sh -- bash script/check_g1_mud.sh --mode replay \
  --checkpoint <path/to/model_699.pt> \
  --output-dir runs/g1_mud/m0_exp09_baseline4 \
  --stage baseline4 \
  --ref-dir runs/muddy_model_CPU_results/E1_E5/E3a_server_loads/exp09_m699
```

### M1: Batched Mud Model Unit Tests & Parity Report

```bash
# Local CPU double (float64) parity & unit tests
PYTHON_BIN=/home/ian/miniconda3/envs/motion-rl/bin/python \
  bash script/test_g1_mud.sh --device cpu --dtype float64 --report-dir /tmp/m1_cpu_f64

# Local CPU float32 parity & unit tests
PYTHON_BIN=/home/ian/miniconda3/envs/motion-rl/bin/python \
  bash script/test_g1_mud.sh --device cpu --dtype float32 --report-dir /tmp/m1_cpu_f32

# Server CUDA float32 parity & unit tests
bash lets_go.sh -- bash script/test_g1_mud.sh --device cuda --dtype float32 --report-dir runs/g1_mud/m1_cuda_f32
```
