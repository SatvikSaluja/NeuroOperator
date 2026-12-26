#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p phase13/cache phase10/cache
exec 9>phase13/cache/run.lock
flock -n 9
timeout 3h bash phase13/speed.sh
timeout 4h bash phase13/controls.sh
timeout 4h bash phase13/inverse.sh
timeout 90m bash phase13/continuous.sh
