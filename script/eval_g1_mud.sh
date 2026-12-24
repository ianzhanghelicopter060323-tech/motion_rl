#!/usr/bin/env bash
# M3 Stage 2 entrypoint: paired rigid-ground vs groundless-mud fixed-policy closed-loop evaluation.
# Compatible with `bash lets_go.sh -- bash script/eval_g1_mud.sh ...`.
#
# Examples:
#   # Short paired run (2 s, single env, seed 42, 1.0 m/s, dt=0.3125 ms, W25 raw_d4a):
#   bash lets_go.sh -- bash script/eval_g1_mud.sh \
#     --checkpoint runs/archive/g1/09-g1-joint-motion/seed42_20261213-025230/model_699.pt \
#     --output-dir runs/g1_mud/m3_paired_2s \
#     --mode paired --duration 2.0 --physics-dt 0.0003125 --speed 1.0 --num-envs 1 --seed 42
#
#   # Full 20 s paired evaluation (same entrypoint, parameterized duration & dt):
#   bash lets_go.sh -- bash script/eval_g1_mud.sh \
#     --checkpoint runs/archive/g1/09-g1-joint-motion/seed42_20261213-025230/model_699.pt \
#     --output-dir runs/g1_mud/m3_paired_20s \
#     --mode paired --duration 20.0 --physics-dt 0.0003125 --speed 1.0 --num-envs 1 --seed 42
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="${ROOT}/src:${ROOT}/script${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PY="$PYTHON_BIN"
elif command -v python >/dev/null 2>&1; then
    PY="python"
else
    PY="python3"
fi

exec "$PY" -u -m mud_GPU_env.eval_g1_mud "$@"
