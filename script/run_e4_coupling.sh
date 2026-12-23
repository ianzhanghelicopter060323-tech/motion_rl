#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
E4_DIR="${ROOT_DIR}/src/muddy_model_CPU_test/e4_mujoco"

E4_PYTHON="${E4_PYTHON:-/home/ian/miniconda3/envs/motion-rl/bin/python}"
E4_PYTHONPATH="${E4_PYTHONPATH:-/tmp/g1audit_d912/deps}"
export PYTHONPATH="${E4_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"

echo "[E4_coupling] Running whole-body G1 mud-foot coupling suite..."
"${E4_PYTHON}" "${E4_DIR}/run_e4_coupling.py" "$@"

echo "[E4_coupling] Plotting synchronized coupling figures..."
python3 "${E4_DIR}/plot_e4_coupling.py"
