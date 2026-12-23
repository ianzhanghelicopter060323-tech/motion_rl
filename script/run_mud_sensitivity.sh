#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 src/muddy_model_CPU_test/sensitivity_check.py
