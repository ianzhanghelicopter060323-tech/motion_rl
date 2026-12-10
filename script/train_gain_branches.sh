#!/usr/bin/env bash
set -euo pipefail
exec python -u "$(dirname -- "${BASH_SOURCE[0]}")/train_gain_branches.py" "$@"
