set -eo pipefail
source env.sh
export PYTHONPATH="phase14/cache/efel:$PYTHONPATH"
exec 9>phase18/cache/confirmation.lock
flock -n 9
test -s phase18/calibration.json && test -s phase18/fresh_sources.json || exit 2
"$ML" phase18/neural.py fresh
"$ML" phase18/reliability.py score
for cohort in phase16 fresh;do "$ML" phase18/overlay.py "$cohort"; done
"$ML" phase18/features.py check
