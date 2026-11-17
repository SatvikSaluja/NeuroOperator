#!/usr/bin/env bash
# Single bounded recovery pass if the controlling terminal disappears.
set -euo pipefail
cd "$(dirname "$0")"/..
exec 6>phase5/logs/recovery.lock
flock -n 6 || exit 0
exec 7>phase5/logs/powered.lock
flock -w 21700 7 || exit 1
exec 7>&-
test ! -e phase5/STOP || exit 0
if [[ -s phase5/logs/release.log ]] && [[ $(tail -1 phase5/logs/release.log) == complete ]]; then exit 0; fi
echo "Single recovery pass $(date -u)"
exec bash phase5/powered.sh
