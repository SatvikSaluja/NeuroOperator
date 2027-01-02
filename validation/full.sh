#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export OUT="$(mktemp -d)"
trap 'rm -rf -- "$OUT"' EXIT
root="$(cd "$(dirname "$0")" && pwd)"
if [[ $# == 2 ]]; then
  "${PYTHON:-python3}" "$root/posterior.py" "$1" "$2"
  cache=$2
elif [[ $# == 1 ]]; then
  cache=$1
else
  echo 'Usage: bash full.sh [weights_directory] cache_directory'
  exit 2
fi
"${PYTHON:-python3}" "$root/analyze.py" "$cache"
"${PYTHON:-python3}" "$root/biological.py"
