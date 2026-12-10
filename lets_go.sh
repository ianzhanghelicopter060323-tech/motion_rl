#!/usr/bin/env bash
# Start an interactive training shell in the current tmux pane.

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    if [[ ! -t 0 || $# -gt 1 ]]; then
        printf 'Run this in an interactive terminal: bash %s [checkpoint.pt]\n' "$0" >&2
        exit 2
    fi
    script_path=$(realpath -e -- "${BASH_SOURCE[0]}") || exit 1
    checkpoint=''
    if [[ $# -eq 1 ]]; then
        checkpoint=$(realpath -e -- "$1") || exit 1
    fi
    export MOTION_RL_5090_START_SHELL=1 MOTION_RL_5090_CHECKPOINT="$checkpoint"
    exec bash --rcfile "$script_path" -i
fi

if [[ ${MOTION_RL_5090_START_SHELL:-} != 1 ]]; then
    printf 'Run this script with: bash "%s"\n' "${BASH_SOURCE[0]}" >&2
    return 0
fi
unset MOTION_RL_5090_START_SHELL

_motion_rl_5090_setup() {
    local repo conda_init conda_env vulkan_icd vulkan_summary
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
    cd -- "$repo" || return 1

    vulkan_summary=$(vulkaninfo --summary) || return 1
    if ! grep -E 'deviceName[[:space:]]*=.*RTX 5090' <<< "$vulkan_summary"; then
        printf 'Vulkan did not expose an RTX 5090. Check VK_ICD_FILENAMES.\n' >&2
        return 1
    fi

    python - "$MOTION_RL_5090_CHECKPOINT" <<'PY'
import importlib.util
import json
import sys
from pathlib import Path

import torch

isaaclab = importlib.util.find_spec("isaaclab")
if not isaaclab or not isaaclab.origin or not Path(isaaclab.origin).is_file():
    raise SystemExit("Isaac Lab source is missing. Check the cloned checkout and its path.")
if not torch.cuda.is_available() or "RTX 5090" not in torch.cuda.get_device_name(0):
    raise SystemExit("PyTorch cuda:0 is not an RTX 5090.")
torch.testing.assert_close(torch.ones(4, device="cuda:0").sum().cpu(), torch.tensor(4.0))
print(f"PyTorch {torch.__version__}; CUDA {torch.version.cuda}")

if sys.argv[1]:
    checkpoint = Path(sys.argv[1])
    params = checkpoint.parent / "params"
    if not (params / "env.pkl").stat().st_size:
        raise SystemExit("Empty params/env.pkl.")
    json.loads((params / "agent.json").read_text())
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not saved["model_state_dict"] or not saved["optimizer_state_dict"]:
        raise SystemExit("The checkpoint is missing model or optimizer state.")
    print(f"Checkpoint iteration {saved['iter']}")
PY
}

if ! _motion_rl_5090_setup; then
    printf 'Training setup failed. Returning to the original shell.\n' >&2
    exit 1
fi
unset -f _motion_rl_5090_setup
unset MOTION_RL_5090_CHECKPOINT
printf 'Training environment ready in %s\nPython: %s\n' "$PWD" "$(command -v python)"
