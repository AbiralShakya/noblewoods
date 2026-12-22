#!/bin/bash
# One command: build a clean virtualenv from this checkout and reproduce the headline numbers.
#   bash repro/run_all.sh [VENV_DIR]
# Writes repro/out/{final_design,b300,circuits}.json and repro/out/SUMMARY.md (compared with repro/expected.json).
# Needs python3.14 (or >= 3.12), network for the pinned dependencies (AccelForge from GitHub), ~1 h on a laptop.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE"); VENV=${1:-/tmp/vlsr-repro-venv}; OUT=$HERE/out
PY=${PYTHON:-python3.14}
if [ -n "$(ls -A "$VENV" 2>/dev/null)" ] && [ ! -f "$VENV/pyvenv.cfg" ]; then
  echo "$VENV exists and is not a virtualenv; not replacing it" >&2; exit 2
fi
rm -rf "$VENV"; $PY -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q --build-constraint "$REPO/constraints-accelforge-build.txt" "$REPO[mapping]"
mkdir -p "$OUT"; cd /tmp            # run outside the checkout so the installed package is the one imported
"$VENV/bin/python" -I "$HERE/circuits.py" "$OUT/circuits.json" > "$OUT/circuits.log"
"$VENV/bin/python" -I "$HERE/b300.py" "$OUT/b300.json" > "$OUT/b300.log" 2>&1
"$VENV/bin/python" -I "$HERE/final_design.py" "$OUT/final_design.json" 1 16 > "$OUT/final_design.log" 2>&1
"$VENV/bin/python" -I "$HERE/summary.py" "$OUT" "$HERE/expected.json"
