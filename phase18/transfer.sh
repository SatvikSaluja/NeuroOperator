set -eo pipefail
source env.sh
case "$1" in
 historical|shift) ;;
 *) exit 2 ;;
esac
test -s "phase18/${1}_sources.json"
"$ML" phase18/neural.py "$1"
"$ML" phase18/overlay.py "$1"
"$ML" phase18/reliability.py score "$1"
