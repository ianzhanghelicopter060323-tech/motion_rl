#!/usr/bin/env bash
# M0 entrypoint: GPU-agnostic preflight check & rigid-ground G1 replay wrapper.
# Compatible with `bash lets_go.sh -- bash script/check_g1_mud.sh ...` and standalone runs.
#
# Examples:
#   # 1. Server environment & version preflight (with optional Isaac preflight):
#   bash lets_go.sh -- bash script/check_g1_mud.sh --mode preflight --isaac-preflight
#
#   # 2. Single-env rigid replay first:
#   bash lets_go.sh -- bash script/check_g1_mud.sh --mode replay \
#     --checkpoint <path/to/model_699.pt> \
#     --output-dir runs/g1_mud/m0_exp09_single \
#     --stage single \
#     --ref-dir runs/muddy_model_CPU_results/E1_E5/E3a_server_loads/exp09_m699
#
#   # 3. 4-env seed42 8s 1.0 m/s baseline:
#   bash lets_go.sh -- bash script/check_g1_mud.sh --mode replay \
#     --checkpoint <path/to/model_699.pt> \
#     --output-dir runs/g1_mud/m0_exp09_b4 \
#     --stage baseline4 \
#     --ref-dir runs/muddy_model_CPU_results/E1_E5/E3a_server_loads/exp09_m699
#
#   # 4. Full 0.5/1.0/2.0 m/s replay (exp09 699 or exp10 399):
#   bash lets_go.sh -- bash script/check_g1_mud.sh --mode replay \
#     --checkpoint <path/to/model_399.pt> \
#     --output-dir runs/g1_mud/m0_exp10_full4 \
#     --stage full4 \
#     --ref-dir runs/muddy_model_CPU_results/E1_E5/E3a_server_loads/exp10_m399
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="${ROOT}/src:${ROOT}/script:${ROOT}/src/muddy_model_CPU_test/e3a_collector${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PY="$PYTHON_BIN"
elif command -v python >/dev/null 2>&1; then
    PY="python"
else
    PY="python3"
fi

exec "$PY" -u -m mud_GPU_env.preflight "$@"
