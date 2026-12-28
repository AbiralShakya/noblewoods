#!/bin/bash
# The stored data of the layout drawings from OpenROAD databases. Needs Docker, 5 GB of memory; a slice or a map takes under a minute, "failed" about half an hour on 6 cores.
#   bash extract_layouts.sh slice NAME FOLDER [DB]        a routed slice: FOLDER holds DB.odb (default routed) and parts.json (array_slice/measure.py) -> data/slice_NAME.npz.xz
#   bash extract_layouts.sh map NAME FOLDER DB LOG        the global router's map in DB.odb (grt), LOG its log                                         -> data/congestion_NAME.npz.xz
#   bash extract_layouts.sh failed NAME FOLDER LIBS       the failed floorplan: route FOLDER/cts.odb (and cts.sdc) globally again, overflow allowed; LIBS holds slow, fast, sram_slow, sram_fast .lib
set -e; HERE=$(cd "$(dirname "$0")" && pwd); KIND=$1; NAME=$2; F=$(cd "$3" && pwd); PY=${PYTHON:-python3}
run() { docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$HERE":/s:ro -v "$F":/f "$@"; }
OR="${ORFS:-openroad/orfs} /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad -exit"
case $KIND in
slice) run -e DB=/f/${4:-routed}.odb -e OUT=/f/drawn $OR /s/export_def.tcl > "$F/drawn.log" 2>&1; "$PY" "$HERE/array_slices_data.py" "$NAME" "$F/drawn.def" "$F/drawn.masters" "$F/parts.json";;
map) run -e DIR=/f -e DB="$4" -e MODE=read -e THREADS=1 $OR /s/global_route.tcl > "$F/map.log" 2>&1; "$PY" "$HERE/array_congestion_data.py" "$NAME" "$F/gcells.tsv" "$F/$5" "$F/macros.tsv";;
failed) run -v "$(cd "$4" && pwd)":/libs:ro -e DIR=/f -e DB=cts -e MODE=route -e THREADS=${THREADS:-6} $OR /s/global_route.tcl > "$F/again.log" 2>&1; "$PY" "$HERE/array_congestion_data.py" "$NAME" "$F/gcells.tsv" "$F/again.log" "$F/macros.tsv";;
esac
