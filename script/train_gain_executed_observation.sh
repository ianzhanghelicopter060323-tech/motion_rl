#!/usr/bin/env bash
# Train from scratch with previous executed setpoints as observations.
set -euo pipefail

if (( $# != 0 )); then
    printf 'Usage: bash script/train_gain_executed_observation.sh\n' >&2
    exit 2
fi

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/train_gain_no_entropy.sh" --executed-observation
