#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
mkdir -p phase5/models
compile_kernel() {
  local name="$1" source="$2" target="phase5/models/$1.$$.tmp"
  shift 2
  g++ -Wall -Wextra -O3 -march=native -fno-math-errno -ffp-contract=off -std=c++17 "$@" -fPIC -shared "phase5/cable/$source.cpp" -o "$target"
  mv "$target" "phase5/models/$name.so"
}
compile_kernel cable step
compile_kernel adaptive adaptive
compile_kernel swift adaptive -DFAST -ffp-contract=fast -funroll-loops
for ticks in 80 160 320; do
  compile_kernel "swift$ticks" adaptive -DFAST "-DREFERENCE_TICKS=$ticks" -ffp-contract=fast -funroll-loops
done
