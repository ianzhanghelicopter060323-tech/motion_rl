#!/usr/bin/env bash
# Start an interactive training shell, or run one command in the training environment.

if [[ ${BASH_SOURCE[0]} == "$0" && ${1:-} != -- ]]; then
    if [[ ! -t 0 || $# -ne 0 ]]; then
        printf 'Usage: bash %s [-- command [args...]] (no arguments requires a terminal)\n' "$0" >&2
        exit 2
    fi
    script_path=$(realpath -e -- "${BASH_SOURCE[0]}") || exit 1
    export MOTION_RL_AUTODL_START_SHELL=1
    exec bash --rcfile "$script_path" -i
fi

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    shift
    if [[ $# -eq 0 ]]; then
        printf 'Supply a command after --.\n' >&2
        exit 2
    fi
elif [[ ${MOTION_RL_AUTODL_START_SHELL:-} != 1 ]]; then
    printf 'Run this script with: bash "%s"\n' "${BASH_SOURCE[0]}" >&2
    return 0
fi
unset MOTION_RL_AUTODL_START_SHELL

_motion_rl_autodl_setup() {
    local repo workspace conda_init conda_env vulkan_icd g1_usd
    repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || return 1
    conda_init=${MOTION_RL_CONDA_INIT:-/root/miniconda3/etc/profile.d/conda.sh}
    workspace=${MOTION_RL_WORKSPACE:-/root/autodl-tmp/motion_ws}
    conda_env=${MOTION_RL_CONDA_ENV:-"$workspace/env"}
    g1_usd="$workspace/cache/isaac-assets/g1_minimal.usd"
    vulkan_icd=${MOTION_RL_VULKAN_ICD:-/root/autodl-tmp/nvidia-headless-icd.json}

    if [[ ! -r "$conda_init" || ! -x "$conda_env/bin/python" || ! -r "$vulkan_icd" ]]; then
        printf 'Check the Conda setup, Python and Vulkan ICD paths:\n  %s\n  %s/bin/python\n  %s\n' \
            "$conda_init" "$conda_env" "$vulkan_icd" >&2
        return 1
    fi
    source "$conda_init" || return 1
    conda activate "$conda_env" || return 1
    # Re-activation can leave Conda base first on PATH in an existing tmux shell.
    export PATH="$conda_env/bin:$PATH"
    export VK_ICD_FILENAMES="$vulkan_icd" OMNI_KIT_ALLOW_ROOT=1
    if [[ -z ${MOTION_RL_G1_USD:-} && -r "$g1_usd" ]]; then
        export MOTION_RL_G1_USD="$g1_usd"
    fi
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

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    exec "$@"
fi
