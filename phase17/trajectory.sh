set -eo pipefail
source env.sh
exec 9>phase17/cache/trajectory.lock
flock -n 9
until [[ -s phase17/development4.csv ]];do
 systemctl --user is-active --quiet develop17 || exit 75
 sleep 10
done
"$SIM" phase17/test.py
"$SIM" phase17/trajectory.py
"$ML" phase17/trajectory_report.py
