#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
if [[ ${1:-} != train ]]; then
    exec python -u "$script_dir/g1_gain.py" "$@"
fi

# Kit can exit from its close call. Start evaluation from the parent shell
# after the training process has exited and released its CUDA context.
handoff=$(mktemp)
trap 'rm -f -- "$handoff"' EXIT
G1_MOTION_EVAL_HANDOFF="$handoff" python -u "$script_dir/g1_gain.py" "$@"
if [[ -s $handoff ]]; then
    mapfile -t evaluation < "$handoff"
    bash "$script_dir/evaluate_g1_motion.sh" --run-dir "${evaluation[0]}" --device "${evaluation[1]}"
fi
