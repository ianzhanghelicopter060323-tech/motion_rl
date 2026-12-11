#!/usr/bin/env bash
# Start an interactive training shell in the current tmux pane.

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    if [[ ! -t 0 || $# -ne 0 ]]; then
        printf 'Run this in an interactive terminal: bash %s\n' "$0" >&2
        exit 2
    fi
    script_path=$(realpath -e -- "${BASH_SOURCE[0]}") || exit 1
    export MOTION_RL_AUTODL_START_SHELL=1
    exec bash --rcfile "$script_path" -i
fi

if [[ ${MOTION_RL_AUTODL_START_SHELL:-} != 1 ]]; then
    printf 'Run this script with: bash "%s"\n' "${BASH_SOURCE[0]}" >&2
    return 0
fi
unset MOTION_RL_AUTODL_START_SHELL

_motion_rl_autodl_setup() {
    local repo conda_init conda_env vulkan_icd
    repo=$(dirname -- "${BASH_SOURCE[0]}")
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
    export VK_ICD_FILENAMES="$vulkan_icd" OMNI_KIT_ALLOW_ROOT=1
    # The NVIDIA ICD can enumerate headless without an X server.
    if [[ -z ${DISPLAY:-} ]]; then
        export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/motion-rl-runtime-$UID}"
        mkdir -p -m 700 -- "$XDG_RUNTIME_DIR" || return 1
    fi
    cd -- "$repo"
}

if ! _motion_rl_autodl_setup; then
    printf 'Training setup failed. Returning to the original shell.\n' >&2
    exit 1
fi
unset -f _motion_rl_autodl_setup
printf 'Training environment ready in %s\nPython: %s\n' "$PWD" "$(command -v python)"
