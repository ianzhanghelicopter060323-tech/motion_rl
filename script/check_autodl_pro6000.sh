#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
vulkan_summary=$(vulkaninfo --summary)
if ! grep -E 'deviceName[[:space:]]*=.*RTX PRO 6000' <<< "$vulkan_summary"; then
    printf 'Vulkan did not expose an RTX PRO 6000. Check VK_ICD_FILENAMES.\n' >&2
    exit 1
fi

python -m pip check
python - <<'PY'
from importlib.metadata import version

for package in ("isaacsim", "isaaclab", "rsl-rl-lib", "torch"):
    print(f"{package} {version(package)}")
PY

exec bash "$repo/script/g1_baseline.sh" train --preflight "$@"
