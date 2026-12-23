#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
E3B_DIR="${ROOT_DIR}/src/muddy_model_CPU_test/e3b_bearing"

echo "[E3b_v2] Running unit tests..."
python3 -m pytest -v "${E3B_DIR}/test_e3b_bearing.py"

echo "[E3b_v2] Running full-step all-env bearing analysis (output -> E3b_v2/)..."
python3 "${E3B_DIR}/run_e3b_v2.py" "$@"
