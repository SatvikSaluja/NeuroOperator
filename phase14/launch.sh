set -e
cd "$(dirname "$0")/.."
systemd-run --user --unit=neuro14-search --collect --working-directory="$PWD" --property=RuntimeMaxSec=200000 --property=Nice=5 /usr/bin/timeout --signal=TERM --kill-after=10 "$(($(date -u -d '2026-12-29 20:00' +%s)-$(date +%s)))" bash phase14/search.sh
