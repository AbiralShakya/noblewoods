#!/usr/bin/env bash
# Run inside the pinned ORFS environment.
# Usage: characterize_mesh.sh FORMAT ROWS COLUMNS TILE_LATENCY PERIOD_NS SIM_LIB WORK RECORD VERILOG OPERANDS
set -eo pipefail
source /OpenROAD-flow-scripts/env.sh >/dev/null 2>&1
set -u
fmt=$1
rows=$2
columns=$3
tile_latency=$4
target=$5
sim_lib=$6
work=$(realpath -m "$7")
record=$(realpath -m "$8")
rtl=$(realpath "$9")
operands=$(realpath "${10}")
tile_rows=${11:-1}
tile_columns=${12:-1}
output_delay=${13:-0}
pe_latency=${NW_PE_LATENCY:-0}
py=${PYTHON:-python3}
sim=physical/openroad/gemmini/measure_mesh.py
source physical/openroad/gemmini/route_stages.sh
phases="$record/phase-times.tsv"
export NW_LIBS=/OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib
export NW_RESULTS="$work/results/nangate45/config/base" NW_CLOCK_PORT=clock
mkdir -p "$record" "$work"
stage_timing_init "$phases"
simulator=${NW_SIMULATOR:-iverilog}
args=(--rows "$rows" --columns "$columns" --tile-latency "$tile_latency" --simulator "$simulator"
      --operands "$operands" --cases "${NW_CASES:-4}" --workers "${NW_ACTIVITY_WORKERS:-1}"
      --tile-rows "$tile_rows" --tile-columns "$tile_columns" --output-delay "$output_delay"
      --pe-latency "$pe_latency")
if [[ "$simulator" == iverilog ]]; then args+=(--iverilog-lib "$sim_lib"); fi
if (( pe_latency > 0 )); then args+=(--stock-netlist "${NW_STOCK_RTL:?missing stock Gemmini RTL}"); fi
flow=(--clock clock)
if [ "${NW_MESH_HIERARCHICAL:-0}" = 1 ]; then flow+=(--hierarchical --skip-sat-sharing); fi
timed_stage "$phases" rtl-preflight "$py" "$sim" "$work/rtl-preflight" "$rtl" "$fmt" "${args[@]}" --period-ps 6000 \
      --record "$record/rtl-preflight.json" > "$record/rtl.log" 2>&1
"$py" physical/openroad/flow/make_vector_config.py "$work/config" "$rtl" Mesh "$target" "${flow[@]}"
route_stages "$work/config/config.mk" "$work" "$record"
drc="$work/reports/nangate45/config/base/5_route_drc.rpt"
test -f "$drc" && test ! -s "$drc"
cp "$drc" "$work/config"/{config.mk,constraint.sdc} "$record/"
NW_CERTIFY_PS=1 NW_OUT="$record/timing.json" timed_stage "$phases" certify openroad -no_init -exit physical/openroad/scripts/nw_analyze.tcl
period=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["certified_period_ps"])' "$record/timing.json")
"$py" physical/openroad/sim/lib2verilog.py "$NW_LIBS" "$work/cells.v" --skip-unsupported
timed_stage "$phases" rtl "$py" "$sim" "$work/rtl" "$rtl" "$fmt" "${args[@]}" --period-ps "$period" \
      --record "$record/rtl-check.json" >> "$record/rtl.log" 2>&1
timed_stage "$phases" gates "$py" "$sim" "$work/gates" "$NW_RESULTS/6_final.v" "$fmt" "${args[@]}" --period-ps "$period" \
      --cells "$work/cells.v" --record "$record/activity.json" > "$record/gate.log" 2>&1
if [ "${NW_ALSO_INPUT_STATIONARY:-0}" = 1 ]; then
  timed_stage "$phases" gates-is "$py" "$sim" "$work/gates-is" "$NW_RESULTS/6_final.v" "$fmt" "${args[@]}" --period-ps "$period" \
        --cells "$work/cells.v" --stationary activations --record "$record/activity-input-stationary.json" \
        > "$record/gate-is.log" 2>&1
fi
hash_inputs=("$NW_LIBS" "$NW_RESULTS"/6_final.{v,spef,sdc} "$rtl")
if (( pe_latency > 0 )); then hash_inputs+=("$NW_STOCK_RTL"); fi
sha256sum "${hash_inputs[@]}" > "$record/hashes.txt"
openroad -version > "$record/openroad.txt"
yosys -V > "$record/yosys.txt"
if [[ "$simulator" == verilator ]]; then
  verilator --version > "$record/simulator.txt"
else
  iverilog -B "$sim_lib" -V 2>&1 | sed -n '1p' > "$record/simulator.txt"
fi

sha256sum "$operands" "${operands%.npz}.json" | cut -d ' ' -f1 > "$record/capture-sha256.txt"
(
  cd "$record"
  sha256sum capture-sha256.txt timing.json timing.json.setup.txt 5_route_drc.rpt rtl-check.json \
    activity.json hashes.txt config.mk constraint.sdc openroad.txt yosys.txt simulator.txt > qualification.sha256
)
