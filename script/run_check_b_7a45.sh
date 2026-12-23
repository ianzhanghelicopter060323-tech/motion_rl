#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHK_DIR="${ROOT_DIR}/src/muddy_model_CPU_test/two_checks_7a45"

E4_PYTHON="${E4_PYTHON:-/home/ian/miniconda3/envs/motion-rl/bin/python}"
E4_PYTHONPATH="${E4_PYTHONPATH:-/tmp/g1audit_d912/deps}"

echo "[Check B 7a45] 1/3 Running 8-patch 3-DOF unit tests..."
python3 -m pytest -v "${CHK_DIR}/test_two_checks_7a45.py"

echo "[Check B 7a45] 2/3 Replaying existing E5 mud configs (read-only) to record pre-step dual-foot quaternions..."
PYTHONPATH="${E4_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}" "${E4_PYTHON}" "${CHK_DIR}/replay_e5_quats_7a45.py"

echo "[Check B 7a45] 3/3 Running benchmark step, multi-step E5 validation, and E3a Isaac Lab 3-DOF screening..."
python3 "${CHK_DIR}/check_b_3dof_experiments.py"
