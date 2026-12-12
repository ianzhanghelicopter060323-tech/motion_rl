#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)

case "${1:-}" in
    A|a) gait=progression ;;
    B|b) gait=phase ;;
    *) printf 'Usage: bash %s A|B [training options]\n' "$0" >&2; exit 2 ;;
esac
shift

workspace=${MOTION_RL_WORKSPACE:-/root/autodl-tmp/motion_ws}
run_id=$(date +%Y%m%d-%H%M%S-%N)
exec bash "$repo/lets_go.sh" -- bash "$repo/script/g1_gain.sh" train \
    --gait "$gait" \
    --output_dir "$workspace/runs/g1_gain/${gait}_from_scratch_$run_id" \
    "$@"
