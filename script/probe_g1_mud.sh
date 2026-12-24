#!/usr/bin/env bash
# M2 entrypoint: Isaac Lab GPU physics probe (stages A / B / C).
# Compatible with `bash lets_go.sh -- bash script/probe_g1_mud.sh ...`.
#
# Examples:
#   # Stage A: groundless rigid-body external wrench verification
#   bash lets_go.sh -- bash script/probe_g1_mud.sh --stage a --output-dir runs/g1_mud/m2_probe_a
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

exec "$PY" -u -m mud_GPU_env.probe_cli "$@"
