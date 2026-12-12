#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
run_id=$(date +%Y%m%d-%H%M%S-%N)

exec bash "$repo/script/g1_gain.sh" train \
    --resume "$repo/runs/g1_gain/zero_entropy_3000/model_250.pt" \
    --max_iterations 3000 \
    --output_dir "$repo/runs/g1_gain/zero_entropy_from250_3000_$run_id" \
    "$@"
