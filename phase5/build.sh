#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
mkdir -p phase5/models
g++ -Wall -Wextra -O3 -march=native -fno-math-errno -ffp-contract=off -std=c++17 -fPIC -shared phase5/cable/step.cpp -o phase5/models/cable.tmp
mv phase5/models/cable.tmp phase5/models/cable.so
