#!/usr/bin/env bash
# Assemble a placed die inside the pinned ORFS image.
# Usage: run_chip.sh INSPECT.json WORK RECORD [make_chip.py options]
# NW_CHIP_PDN_ONLY=1 stops after the fixed-macro supply analyses. NW_IR_CASES selects a subset of the bump
# cases for timing probes; a complete record requires all three.
set -eo pipefail
source /OpenROAD-flow-scripts/env.sh >/dev/null 2>&1
set -u
inspect=$(realpath "$1"); work=$(realpath -m "$2"); record=$(realpath -m "$3")
shift 3
here=$(cd "$(dirname "$0")" && pwd)
if [[ "$work" == "$record" || "$work/" == "$record/"* || "$record/" == "$work/"* ]]; then
  echo 'Use separate work and record directories.' >&2
  exit 2
fi
# Claim both destinations once. ORFS caches intermediate targets by work directory.
mkdir -p "$(dirname "$work")" "$(dirname "$record")"
mkdir "$record" "$work"
export NW_OPENROAD_BIN
NW_OPENROAD_BIN=$(realpath "$(command -v "${NW_CHIP_OPENROAD:-openroad}")")
export NW_OPENROAD_TIMES="$record/openroad-step-times.tsv"
openroad_exe="$here/time_openroad.sh"
printf 'step\twall_seconds\tuser_seconds\tsystem_seconds\tmax_rss_kib\texit_status\n' > "$NW_OPENROAD_TIMES"
printf 'step\twall_seconds\texit_status\n' > "$record/step-times.tsv"
: > "$record/flow.log"
run_step() {
  local step=$1 start end status=0
  shift
  start=$(date +%s%N)
  "$@" || status=$?
  end=$(date +%s%N)
  awk -v step="$step" -v ns="$((end - start))" -v status="$status" \
    'BEGIN {printf "%s\t%.6f\t%d\n", step, ns / 1e9, status}' >> "$record/step-times.tsv"
  return "$status"
}
run_step generate python3 "$here/make_chip.py" "$inspect" "$work/chip" "$@" > "$record/chip-inputs.json"
run_flow_step() {
  NW_OPENROAD_STEP=$1 run_step "$1" make -C /OpenROAD-flow-scripts/flow DESIGN_CONFIG="$work/chip/config.mk" WORK_HOME="$work" \
    OPENROAD_EXE="$openroad_exe" NUM_CORES="${NUM_CORES:-8}" "$1" >> "$record/flow.log" 2>&1
}
"$openroad_exe" -version > "$record/openroad.txt"
export PLATFORM_DIR=/OpenROAD-flow-scripts/flow/platforms/nangate45
export NW_LIBS="$PLATFORM_DIR/lib/NangateOpenCellLibrary_typical.lib $work/chip/blocks.lib"
export NW_RESULTS="$work/results/nangate45/chip/base" NW_OUT="$record/chip-openroad.json" NW_VDD=1.1
export NW_PSM_SOURCES="$work/chip/psm_sources.tcl"
run_flow_step synth
run_flow_step floorplan
for case in ${NW_IR_CASES:-reference pad_0.6x spacing_2x}; do
  export NW_IR_CASE="$case"
  # Per-source debug lines can dominate the logs. Retain the applied source count and all diagnostics.
  NW_OPENROAD_STEP="ir-$case" run_step "ir-$case" "$openroad_exe" -no_init -exit \
    -metrics "$record/ir-$case.metrics.json" "$here/chip_ir.tcl" 2>&1 |
    sed -u '/Adding source node [0-9]/d; /Searching for source nodes in (/d' >> "$record/ir.log"
  gzip -n "$NW_OUT.$case.voltage.csv"
done
mode=ir
if [[ ${NW_CHIP_PDN_ONLY:-0} != 1 ]]; then
  for step in place cts grt; do
    run_flow_step "$step"
  done
  logs="$work/logs/nangate45/chip/base"
  cp "$logs"/{4_1_cts,5_1_grt}.log "$record/"
  mode=full
fi
python3 "$here/collect_chip.py" --finish "$mode" "$record" "$work" "$NW_OPENROAD_BIN" "$inspect"
