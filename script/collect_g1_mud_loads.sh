#!/usr/bin/env bash
# Server entrypoint for E3a G1 physics-substep foot-force & COM collection.
# Usage on AutoDL / Isaac Lab server:
#   bash lets_go.sh -- bash script/collect_g1_mud_loads.sh \
#     --checkpoint runs/archive/g1/09-g1-joint-motion/seed42_20261213-025230/model_699.pt \
#     --output-dir runs/muddy_model_CPU_results/E1_E5/E3a_server_loads/exp09_m699 \
#     --speeds 0.5 1.0 2.0 --num-envs 4 --duration 8.0 --seed 42
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="${ROOT}/src:${ROOT}/script:${ROOT}/src/muddy_model_CPU_test/e3a_collector${PYTHONPATH:+:${PYTHONPATH}}"

exec python -u "${ROOT}/src/muddy_model_CPU_test/e3a_collector/collect_g1_loads.py" "$@"
