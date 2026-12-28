#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
left=$((1800316800-$(date +%s)))
test "$left" -gt 0
systemd-run --user --collect --unit=control14 -p RuntimeMaxSec="$left" -p Nice=5 -p MemoryMax=9G --working-directory="$PWD" bash phase14/controls/queue.sh
