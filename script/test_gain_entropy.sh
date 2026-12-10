#!/usr/bin/env bash
# Resume a matched zero-entropy and small-entropy pair with the same gain-rate cap.
set -euo pipefail

if (( $# != 3 )); then
    printf 'Usage: bash %s CHECKPOINT MAX_ITERATIONS OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

checkpoint=$(realpath -e -- "$1")
max_iterations=$2
out=$(realpath -m -- "$3")
params=$(dirname -- "$checkpoint")/params
if [[ ! -f "$checkpoint" || ! -r "$params/env.pkl" || ! -r "$params/agent.json" ]]; then
    printf 'Checkpoint must be alongside readable params/env.pkl and params/agent.json.\n' >&2
    exit 2
fi
if [[ ! "$max_iterations" =~ ^[1-9][0-9]*$ ]]; then
    printf 'MAX_ITERATIONS must be a positive integer.\n' >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
printf 'Experiment output: %s\n' "$out"

final_model="model_$((max_iterations - 1)).pt"
status=0
for pair in zero_entropy:0 small_entropy:0.001; do
    mode=${pair%%:*}
    entropy=${pair#*:}
    if bash script/train_gain.sh --headless --resume "$checkpoint" \
        --max_iterations "$max_iterations" --entropy-coef "$entropy" \
        --action-rate effective --previous-action executed --gain-rate-limit 1.0 0.1 \
        --log_dir "$out/$mode" 2>&1 | tee "$out/$mode.log"; then
        if [[ ! -s "$out/$mode/$final_model" ]]; then
            printf 'Missing final checkpoint: %s/%s/%s\n' "$out" "$mode" "$final_model" >&2
            status=1
        fi
    else
        status=$?
    fi
done
exit "$status"
