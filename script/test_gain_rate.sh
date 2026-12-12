#!/usr/bin/env bash
# Resume both arms from the same checkpoint and vary only the gain-rate limit.
set -euo pipefail

if (( $# != 5 )); then
    printf 'Usage: bash %s CHECKPOINT MAX_ITERATIONS MAX_KP_STEP MAX_KD_STEP OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

checkpoint=$(realpath -e -- "$1")
max_iterations=$2
kp_step=$3
kd_step=$4
out=$(realpath -m -- "$5")
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"

status=0
for mode in uncapped capped; do
    if [[ $mode == uncapped ]]; then
        limit=(--no-gain-rate-limit)
    else
        limit=(--gain-rate-limit "$kp_step" "$kd_step")
    fi
    python -u script/train_gain.py --headless --resume "$checkpoint" \
        --max_iterations "$max_iterations" --entropy-coef 0 \
        --action-rate effective --previous-action executed \
        --log_dir "$out/$mode" "${limit[@]}" 2>&1 | tee "$out/$mode.log" || status=$?
done
exit "$status"
