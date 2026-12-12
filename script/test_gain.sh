#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
PYTHONPATH=src OMP_NUM_THREADS=1 exec python -m unittest discover -s tests -v "$@"
