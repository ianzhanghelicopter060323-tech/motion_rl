#!/usr/bin/env bash
# Verify the migrated Isaac Lab environment and the checkpoint for the A/B run.

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
    printf 'Run the check with: bash "%s" /path/to/model_750.pt\n' "${BASH_SOURCE[0]}" >&2
    printf 'To activate the current shell, source its_go.sh from the repository root.\n' >&2
    return 0
fi

set -e

if [[ $# -ne 1 ]]; then
    printf 'Usage: bash %s /path/to/model_750.pt\n' "$0" >&2
    exit 2
fi

checkpoint=$(realpath -e -- "$1")
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source "$repo/its_go.sh"
test -r "$repo/script/action_rate_ablation.py"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
vulkan_summary=$(vulkaninfo --summary)
if ! grep -E 'deviceName[[:space:]]*=.*RTX 5090' <<< "$vulkan_summary"; then
    printf 'Vulkan did not expose an RTX 5090. Check VK_ICD_FILENAMES.\n' >&2
    exit 1
fi

python -m pip check
python - "$checkpoint" <<'PY'
import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path

import torch

checkpoint = Path(sys.argv[1])
params = checkpoint.parent / "params"
if not (params / "env.pkl").stat().st_size:
    raise SystemExit("Empty params/env.pkl")
agent = json.loads((params / "agent.json").read_text())

isaaclab = importlib.util.find_spec("isaaclab")
if not isaaclab or not isaaclab.origin or not Path(isaaclab.origin).is_file():
    raise SystemExit("Isaac Lab source is missing. Check the cloned checkout and its path.")
for package in ("isaacsim", "isaaclab", "rsl-rl-lib", "torch"):
    print(f"{package} {importlib.metadata.version(package)}")

if not torch.cuda.is_available() or "RTX 5090" not in torch.cuda.get_device_name(0):
    raise SystemExit("PyTorch cuda:0 is not an RTX 5090.")
torch.testing.assert_close(torch.ones(4, device="cuda:0").sum().cpu(), torch.tensor(4.0))
saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
if not saved["model_state_dict"] or not saved["optimizer_state_dict"]:
    raise SystemExit("The checkpoint is missing model or optimizer state.")
print(f"CUDA {torch.version.cuda}, capability {torch.cuda.get_device_capability(0)}")
print(f"Checkpoint iteration {saved['iter']}; rollout steps per env: {agent['num_steps_per_env']}")
PY
