#!/usr/bin/env bash
set -euo pipefail
exec python -u "$(dirname -- "${BASH_SOURCE[0]}")/evaluate_g1_motion.py" "$@"
