#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
workspace=${MOTION_RL_WORKSPACE:-/root/autodl-tmp/motion_ws}
checkpoint=${MOTION_RL_G1_CHECKPOINT:-"$workspace/checkpoints/g1/lower-gain-first-3000/model_200.pt"}
run_id=$(date +%Y%m%d-%H%M%S-%N)

exec bash "$repo/lets_go.sh" -- bash "$repo/script/g1_gain.sh" train \
    --resume "$checkpoint" \
    --num_envs 2048 \
    --max_iterations 3000 \
    --output_dir "$workspace/runs/g1_gain/zero_entropy_from200_3000_$run_id" \
    "$@"
