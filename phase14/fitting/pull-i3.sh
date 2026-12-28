set -eo pipefail
source env.sh
C=phase14/cache/fit
mkdir -p "$C/incoming-i3"
while true; do
    if rsync -az --timeout=90 --ignore-existing --include='*.npz' --exclude='*' \
      -e "ssh -o StrictHostKeyChecking=yes -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=8 -i $HOME/.ssh/neurooperator_i3 -p 2222" \
      satvik@192.168.29.207:neuro-i3/phase14/cache/fit/jobs/ "$C/incoming-i3/"; then
        FROM_I3=1 "$SIM" phase14/fitting/collect.py
        if (( $(find "$C/incoming-i3" -name '*.npz' | wc -l) == 288 )); then exit 0; fi
    else echo 'i3 unreachable, retrying'; fi
    sleep 900
done
