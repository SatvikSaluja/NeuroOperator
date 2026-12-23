#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
c=phase6/stress.json
d=phase6/stress-v1
timeout 360 "$SIM" phase6/stress_mid.py "$c" 0 & a=$!
timeout 360 "$SIM" phase6/stress_mid.py "$c" 1 & b=$!
wait "$a"
wait "$b"
timeout 300 "$ML" phase6/stress_eval.py "$c" mid frozen mixed > "$d/mid.log"
