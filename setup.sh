#!/usr/bin/env bash
set -eu
source env.sh
mkdir -p .local out figures data
if [ ! -e .local/hnn_core/__init__.py ]; then
  tar -xzf vendor/hnn-core-47f411e4.tar.gz -C .local hnn_core
fi
compiler=$(realpath "$(dirname "$SIM")/nrnivmodl")
python=$(realpath -s "$SIM")
if [ ! -f .local/hnn_core/mod/x86_64/libnrnmech.so ]; then
  (cd .local/hnn_core/mod && "$python" "$compiler")
fi
"$SIM" -c 'import hnn_core;print(hnn_core.__file__)'
