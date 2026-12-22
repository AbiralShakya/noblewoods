#!/bin/bash
# Full SFU sign-off: Yosys -> OpenROAD (flow.tcl) -> STA at slow/typical/fast (sta.tcl) -> GLS with SDF.
#   OUT=<dir> PLAT=<ORFS>/flow/platforms/nangate45 TLIB=<OpenROAD>/test/Nangate45 bash run_flow.sh
# Tools: yosys, OpenROAD d623365 at $OPENROAD (default: openroad on PATH), ORFS nangate45 platform
# at $PLAT, NanGate45 corner libraries at $TLIB (OpenROAD test/Nangate45), Icarus Verilog.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
OUT=${OUT:?set OUT}; mkdir -p "$OUT"
OPENROAD=${OPENROAD:-openroad}
export PLAT=${PLAT:?set PLAT to flow/platforms/nangate45 of OpenROAD-flow-scripts}
export TLIB=${TLIB:?set TLIB to test/Nangate45 of an OpenROAD checkout}
export OUT THREADS=${THREADS:-4} UTIL=${UTIL:-55} DENSITY=${DENSITY:-0.60}
sed -e "s|LIB_SLOW|$TLIB/Nangate45_slow.lib|g" -e "s|OUT_DIR|$OUT|g" synth.ys > "$OUT/synth.ys"
yosys -q -l "$OUT/synth.log" "$OUT/synth.ys"
"$OPENROAD" -version > "$OUT/openroad_version.txt"
"$OPENROAD" -no_init -exit flow.tcl > "$OUT/flow.log" 2>&1
if grep -q "^\[ERROR" "$OUT/flow.log" || ! grep -q "=== STAGE done" "$OUT/flow.log"; then
  echo "flow failed: see $OUT/flow.log"; grep -m5 "^\[ERROR" "$OUT/flow.log"; exit 1
fi
for c in slow typ fast; do
  CORNER=$c LIB=$TLIB/Nangate45_$c.lib "$OPENROAD" -no_init -exit sta.tcl > "$OUT/sta_$c.log" 2>&1
done
# gate-level simulation of the routed netlist with each corner's SDF (interconnect and cell delays)
python3 "$here/../sim/lib2verilog.py" --help >/dev/null 2>&1 || true
