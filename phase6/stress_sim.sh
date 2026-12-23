#!/bin/bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
source env.sh
d=phase6/stress-v1
exec 7>"$d/sim.lock"
flock -n 7 || exit 75
export END_TIME=$(($(date +%s)+2000))
solve(){ timeout 600 "$SIM" phase6/stress_data.py phase6/stress.json "$@" >>"$d/$1-$2-$3.log" 2>&1; }
(solve train 16 0 1;solve cal 16 0 1) & a=$!
(solve test 16 0 2;solve general 16 0 1) & b=$!
(solve test 16 1 2;solve l5 16 0 1) & c=$!
(for n in 16 32 64 128;do solve size "$n" 0 1;done) & e=$!
rc=0
for p in "$a" "$b" "$c" "$e";do wait "$p" || rc=1;done
exit "$rc"
