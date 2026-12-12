#!/bin/bash
set -uo pipefail
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/motion_rl/env
export VK_ICD_FILENAMES=/root/autodl-tmp/nvidia-headless-icd.json
export ACCEPT_EULA=Y
export OMNI_KIT_ALLOW_ROOT=1
export PYTHONUNBUFFERED=1
cd /root/autodl-tmp/motion_rl/repos/IsaacLab
date -Is
git rev-parse HEAD
start=$(date +%s)
python scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Flat-Unitree-Go2-v0 --headless --num_envs 64 --max_iterations 2 --seed 42 --run_name smoke64_seed42 --logger tensorboard
rc=$?
echo "EXIT_CODE=$rc ELAPSED_SECONDS=$(($(date +%s)-start))"
echo "$rc" > /root/autodl-tmp/motion_rl/runs/go2_smoke64.exit
date -Is
exit "$rc"
