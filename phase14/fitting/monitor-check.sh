#!/bin/bash
set -eu
root=phase14/cache/fit/monitor
for role in i3 i5; do
 ip=207
 if [[ $role == i5 ]]; then ip=168; fi
 mkdir -p "$root/$role"
 rsync -az --timeout=60 -e "ssh -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=6 -i $HOME/.ssh/neurooperator_$role -p 2222" "satvik@192.168.29.$ip:neuro-$role/$root/$role/" "$root/$role/"
done
python3 - <<'PY'
import json
from pathlib import Path
from collections import Counter
p=Path('phase14/cache/fit')
seen=set()
for folder in sorted((p/'monitor').iterdir()):
    lines=(folder/'samples.jsonl').read_text().splitlines()
    latest=json.loads(lines[-1])
    workers=list(latest['workers'].values())
    counts=Counter()
    for f in folder.glob('*.json'):
        record=json.loads(f.read_text())
        assert record['job'] not in seen
        seen.add(record['job'])
        c=record['counters']
        if f.stem.endswith(('-abc','-hybrid')):
            counts['paired-arm records']+=1
            for b in [128,256]:
                counts[str(b)+' present']+=int(c.get(f'calls{b}_calls')==b)
    print(folder.name,len(lines),'samples',latest['active_fits'],'fits',len(workers),'processes',
          sum(w[7]!=['1']*3 for w in workers),'thread env exceptions',dict(counts))
print(len(seen),'unique counter records;',len(list((p/'jobs').glob('*.npz'))),'central results (sync lag possible)')
PY
