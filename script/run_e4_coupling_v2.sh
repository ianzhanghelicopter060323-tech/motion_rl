#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
E4_DIR="${ROOT_DIR}/src/muddy_model_CPU_test/e4_mujoco"

E4_PYTHON="${E4_PYTHON:-/home/ian/miniconda3/envs/motion-rl/bin/python}"
E4_PYTHONPATH="${E4_PYTHONPATH:-/tmp/g1audit_d912/deps}"
export PYTHONPATH="${E4_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"

echo "[E4_v2] Running matched-preload true-lift coupling verification..."
"${E4_PYTHON}" "${E4_DIR}/run_e4_coupling_v2.py" "$@"
