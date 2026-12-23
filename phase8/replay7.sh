#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export ML=$(realpath -s "$ML") SIM=$(realpath -s "$SIM")
mkdir -p phase8/cache
d=phase8/cache/fresh
if ! test -d "$d/.git";then
 git clone --no-hardlinks . "$d"
 git -C "$d" checkout -q f5cc3ff
fi
test "$(git -C "$d" rev-parse --short HEAD)" = f5cc3ff
if ! test -e "$d/.local";then ln -s "$PWD/.local" "$d/.local";fi
(cd "$d" && bash phase7/run.sh)
"$ML" phase8/clonecheck.py
if ! test -e phase8/cache/metadata.json; then
 curl -fsSL --max-time 120 "$("$ML" -c 'import json;print(json.load(open("phase7/sources.json"))["metadata"])')" -o phase8/cache/metadata.part
 mv phase8/cache/metadata.part phase8/cache/metadata.json
fi
AUDIT_FRESH=1 "$ML" phase8/audit.py
