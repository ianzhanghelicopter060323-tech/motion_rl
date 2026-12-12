#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
workspace=${MOTION_RL_WORKSPACE:-/root/autodl-tmp/motion_ws}
run_id=$(date +%Y%m%d-%H%M%S-%N)
exec bash "$repo/lets_go.sh" -- bash "$repo/script/g1_gain.sh" train \
    --output_dir "$workspace/runs/g1_gain/tracking_2ms_$run_id" \
    "$@" --tracking-speed 2.0
