#!/bin/bash
set -eo pipefail
cd /home/satvik/Neurooperator
echo "Logical CPUs: $(nproc)"
free -h
for i in {1..30}; do
  systemctl --user show-environment >/dev/null 2>&1 && break
  sleep 1
done
if ! test -s phase14/long-inference.csv && ! systemctl --user is-active --quiet neuro14-search; then
  if (( $(date +%s) < $(date -ud '2026-12-29 20:00' +%s) ));then bash phase14/launch.sh;else echo 'Earlier study cutoff passed';fi
fi
if ! test -s phase14/fitting/time.csv && ! systemctl --user is-active --quiet fit14; then
  bash phase14/fitting/launch.sh
fi
for unit in neuro14-search fit14;do
  systemctl --user is-active "$unit" || true
done
