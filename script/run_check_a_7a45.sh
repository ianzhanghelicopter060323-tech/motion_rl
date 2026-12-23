#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "[Check A 7a45] Running original-model suction sensitivity audit..."
python3 "${ROOT_DIR}/src/muddy_model_CPU_test/two_checks_7a45/check_a_suction_audit.py"
