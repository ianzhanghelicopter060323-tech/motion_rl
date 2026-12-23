#!/usr/bin/env bash
set -euo pipefail

# Portable CPU dependency environment for E4 (USD -> MJCF + MuJoCo CPU policy replay):
#   Required packages: torch (CPU), mujoco>=3.3, usd-core (pxr), numpy, scipy, pytest
#   If running outside Codex's pre-staged /tmp/g1audit_d912/deps, override E4_PYTHON and E4_PYTHONPATH:
#     pip install --index-url https://download.pytorch.org/whl/cpu torch
#     pip install mujoco usd-core numpy scipy pytest
#   Official USD asset (g1_minimal.usd, SHA256 4f5e0600f24bed04d4c45b3921b6f3d7b6205463b0b1ac051cf2883dd3aaee67):
#     https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/Robots/Unitree/G1/g1_minimal.usd

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
E4_DIR="${ROOT_DIR}/src/muddy_model_CPU_test/e4_mujoco"

E4_PYTHON="${E4_PYTHON:-/home/ian/miniconda3/envs/motion-rl/bin/python}"
E4_PYTHONPATH="${E4_PYTHONPATH:-/tmp/g1audit_d912/deps}"
export PYTHONPATH="${E4_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"

echo "[E4] Running unit tests (USD->MJCF + rigid-ground policy replay)..."
"${E4_PYTHON}" -m unittest -v "${E4_DIR}/test_e4_mujoco.py"

echo "[E4] Running full rigid-ground replay (exp09_m699 & exp10_m399 x 0.5/1.0/2.0 m/s)..."
"${E4_PYTHON}" "${E4_DIR}/run_e4_rigid_replay.py" "$@"
