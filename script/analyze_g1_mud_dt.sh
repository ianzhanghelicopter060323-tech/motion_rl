#!/usr/bin/env bash
# M3 Stage 1 entrypoint: physics-dt convergence analyzer & isolated GPU runner.
# Compatible with `bash lets_go.sh -- bash script/analyze_g1_mud_dt.sh ...` and local CPU analysis.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="${ROOT}/src:${ROOT}/script${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PY="$PYTHON_BIN"
elif command -v python >/dev/null 2>&1 && python -c "import numpy" >/dev/null 2>&1; then
    PY="python"
elif [[ -x "${HOME}/miniconda3/envs/motion-rl/bin/python" ]]; then
    PY="${HOME}/miniconda3/envs/motion-rl/bin/python"
else
    PY="python3"
fi

exec "$PY" -u -m mud_GPU_env.dt_runner "$@"
