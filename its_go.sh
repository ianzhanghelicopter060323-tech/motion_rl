#!/usr/bin/env bash
# Source this file in the tmux pane where training will run.

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    printf 'Run this in your training shell: source "%s"\n' "$0" >&2
    exit 1
fi

_motion_rl_activate_training() {
    local repo conda_init conda_env vulkan_icd
    repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || return 1
    conda_init=${MOTION_RL_CONDA_INIT:-/root/miniconda3/etc/profile.d/conda.sh}
    conda_env=${MOTION_RL_CONDA_ENV:-/root/autodl-tmp/motion_ws/env}
    vulkan_icd=${MOTION_RL_VULKAN_ICD:-/root/autodl-tmp/nvidia-headless-icd.json}

    if [[ ! -r "$conda_init" || ! -x "$conda_env/bin/python" || ! -r "$vulkan_icd" ]]; then
        printf 'Check the Conda setup, Python and Vulkan ICD paths:\n  %s\n  %s/bin/python\n  %s\n' \
            "$conda_init" "$conda_env" "$vulkan_icd" >&2
        return 1
    fi

    source "$conda_init" || return 1
    conda activate "$conda_env" || return 1
    export VK_ICD_FILENAMES="$vulkan_icd"
    export OMNI_KIT_ALLOW_ROOT=1
    cd -- "$repo" || return 1
    printf 'Training environment ready in %s\nPython: %s\n' "$PWD" "$(command -v python)"
}

if _motion_rl_activate_training; then
    unset -f _motion_rl_activate_training
else
    unset -f _motion_rl_activate_training
    return 1
fi
