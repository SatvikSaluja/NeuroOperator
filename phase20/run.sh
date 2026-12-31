#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
sha256sum --quiet -c phase19/hashes.txt
if [[ ${1:-verify} == replay ]]; then
 for name in oracle references prob paths metadata native checks; do
  pythonbin=$ML
  case $name in metadata|native) pythonbin=$SIM;; esac
  "$pythonbin" phase20/$name.py
 done
fi
"$ML" phase20/verify.py
