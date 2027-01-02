#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export OUT="$(mktemp -d)"
trap 'rm -rf -- "$OUT"' EXIT
"${PYTHON:-python3}" demo.py
