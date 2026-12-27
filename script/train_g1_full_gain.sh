#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
exec bash "$repo/lets_go.sh" -- python -u "$repo/script/g1_full_gain_replay.py" "$@"
