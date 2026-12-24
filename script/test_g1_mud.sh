#!/usr/bin/env bash
# M1 entrypoint: run Mud Model V1.0 sha256 check, M1 unit tests, and CPU/GPU parity error report.
# Compatible with `bash lets_go.sh -- bash script/test_g1_mud.sh ...` and local conda/venv runs.
#
# Examples:
#   # Local CPU float64 + float32 parity & unit tests:
#   PYTHON_BIN=/home/ian/miniconda3/envs/motion-rl/bin/python \
#     bash script/test_g1_mud.sh --device cpu --dtype float64 --report-dir /tmp/m1_cpu_f64
#
#   # Server CUDA float32 parity & unit tests:
#   bash lets_go.sh -- bash script/test_g1_mud.sh --device cuda --dtype float32 --report-dir runs/g1_mud/m1_cuda_f32
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PY="$PYTHON_BIN"
elif command -v python >/dev/null 2>&1 && python -c "import torch" >/dev/null 2>&1; then
    PY="python"
elif [[ -x "${HOME}/miniconda3/envs/motion-rl/bin/python" ]]; then
    PY="${HOME}/miniconda3/envs/motion-rl/bin/python"
else
    PY="python3"
fi

DEVICE="cpu"
DTYPE="float64"
REPORT_DIR=""
SKIP_UNITTEST=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --device)
            DEVICE="$2"; shift 2 ;;
        --dtype)
            DTYPE="$2"; shift 2 ;;
        --report-dir)
            REPORT_DIR="$2"; shift 2 ;;
        --skip-unittest)
            SKIP_UNITTEST=1; shift ;;
        *)
            EXTRA_ARGS+=("$1"); shift ;;
    esac
done

echo "[M1] Verifying frozen Mud Model V1.0 manifest..."
(cd "$ROOT" && sha256sum -c src/muddy_model_CPU_test/mud_model_v1.sha256)

if [[ "$SKIP_UNITTEST" -eq 0 ]]; then
    echo "[M1] Running M1 unit tests with $PY (device=$DEVICE, dtype=$DTYPE)..."
    M1_TEST_DEVICE="$DEVICE" M1_TEST_DTYPE="$DTYPE" \
        "$PY" -m unittest discover -s "${ROOT}/tests/mud_GPU_env" -p "test_m1_*.py" -v
fi

REPORT_FLAGS=()
if [[ -n "$REPORT_DIR" ]]; then
    mkdir -p "$REPORT_DIR"
    REPORT_FLAGS=(
        --output-json "${REPORT_DIR}/parity_${DEVICE//:/_}_${DTYPE}.json"
        --output-md "${REPORT_DIR}/parity_${DEVICE//:/_}_${DTYPE}.md"
    )
fi

echo "[M1] Running parity suite (device=$DEVICE, dtype=$DTYPE)..."
"$PY" -u -m mud_GPU_env.parity_suite --device "$DEVICE" --dtype "$DTYPE" "${REPORT_FLAGS[@]}" "${EXTRA_ARGS[@]}"

echo "[M1] Re-verifying frozen Mud Model V1.0 manifest..."
(cd "$ROOT" && sha256sum -c src/muddy_model_CPU_test/mud_model_v1.sha256)
