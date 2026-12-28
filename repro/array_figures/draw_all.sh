#!/bin/bash
# Every drawing of docs/figures/array_figures.md from the stored data, a few seconds. PYTHON needs matplotlib and numpy.
set -e; cd "$(dirname "$0")"
for f in draw_array_slices draw_sum_ports draw_split_changes draw_array_congestion; do "${PYTHON:-python3}" $f.py "$@"; done
