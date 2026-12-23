#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CODE_DIR="$ROOT/src/muddy_model_CPU_test"
OUT_BASE="${1:-$ROOT/runs/muddy_model_CPU_results/E1_E5}"

cd "$CODE_DIR"
python3 -m pytest -v test_muddy_cpu.py
python3 experiments.py \
  --data-dir "$ROOT/runs/muddy_model_CPU_results/inputs" \
  --output-dir "$OUT_BASE/E1_baseline"
python3 e2_validation.py \
  --img "$ROOT/runs/muddy_model_CPU_results/E1_E5/E2_validation/inputs/figS12_bc_400dpi.png" \
  --output-dir "$OUT_BASE/E2_validation"
