#!/usr/bin/env bash
# Only the committed Phase 16 folder. No candidate libraries or cached checkpoints.
set -euo pipefail
cd "$(dirname "$0")"/..
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
echo "Checking $(git rev-parse HEAD)"
git archive HEAD -- phase16 | tar -x -C "$tmp"
cd "$tmp"
test ! -d phase16/cache
"${PYTHON:-python3}" -I -u phase16/verify_results.py
