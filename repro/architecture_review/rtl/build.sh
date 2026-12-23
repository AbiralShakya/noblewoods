#!/bin/sh
# build.sh ROWS COLUMNS ROWS_PER_CLOCK ACCESSES_PER_COLUMN RING_GROUPS SLOTS OUT [HOP HARNESS]   (needs verilator 5 and g++)
here=$(cd "$(dirname "$0")" && pwd)
verilator --cc --exe --build -j 2 -O3 --unroll-count 9 --x-assign fast -Wno-fatal -Wno-WIDTH -Wno-BLKSEQ --top-module array_top \
  -CFLAGS "-O3 -march=native -DR_=$1 -DC_=$2 -DLR_=$3 -DRING_=$5 -DA_=$4 -DHOP_=${8:-1}" -GR=$1 -GC=$2 -GLR=$3 -GA=$4 -GRING=$5 -GSLOTS=$6 -GHOP=${8:-1} \
  "$here/array_top.sv" "$here/${9:-harness.cpp}" --Mdir "$7" -o sim > "$7.log" 2>&1 || { grep -E "%Error|error:" "$7.log" | head; exit 1; }
