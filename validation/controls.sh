#!/usr/bin/env bash
set -euo pipefail
export OUT="$(mktemp -d)"
trap 'rm -rf -- "$OUT"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"${PYTHON:-python3}" "$(dirname "$0")/controls.py"
