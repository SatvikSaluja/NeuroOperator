#!/usr/bin/env bash
# Linux x86-64, Python 3.12, make and a C/C++ toolchain.
set -euo pipefail
cd "$(dirname "$0")"
python3.12 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu' -r requirements.txt
SIM="$PWD/.venv/bin/python" ML="$PWD/.venv/bin/python" bash setup.sh
