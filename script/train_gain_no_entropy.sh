#!/usr/bin/env bash
# Run the fresh Go2 PPO experiment with the entropy coefficient set to zero.
set -euo pipefail

observation=raw
run_suffix=
if [[ $# == 1 && "$1" == --executed-observation ]]; then
    observation=executed
    run_suffix=-executed-observation
elif (( $# != 0 )); then
    printf 'Usage: bash script/train_gain_no_entropy.sh [--executed-observation]\n' >&2
    exit 2
fi

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo_dir"

run_root="$repo_dir/runs/go2_gain"
mkdir -p -- "$run_root"
run_dir=$(mktemp -d -- "$run_root/seed42-effective-no-entropy${run_suffix}-$(date +%Y%m%d-%H%M%S).XXXXXX")
printf 'Training log: %s.log\n' "$run_dir"

python -u script/train_gain.py \
    --headless --num_envs 2048 --seed 42 --max_iterations 3000 --save_interval 50 \
    --action-rate effective --entropy-coef 0 --previous-action "$observation" \
    --log_dir "$run_dir" 2>&1 | tee "$run_dir.log"

if [[ ! -s "$run_dir/model_2999.pt" ]]; then
    printf 'Training ended without the final checkpoint. See %s.log\n' "$run_dir" >&2
    exit 1
fi
