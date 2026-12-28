set -e
cd "$(dirname "$0")/../.."
left=$(($(date -ud '2027-01-19' +%s)-$(date +%s)))
test "$left" -gt 0
systemd-run --user --collect --unit=fit14 --property=Nice=5 --property=RuntimeMaxSec="$left" --working-directory="$PWD" bash phase14/fitting/queue.sh
