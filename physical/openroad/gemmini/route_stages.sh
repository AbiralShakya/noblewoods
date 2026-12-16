# Shared by the Gemmini block and mesh drivers.
stage_timing_init() {
  printf 'stage\twall_seconds\texit_status\n' > "$1"
}

timed_stage() {
  local timing=$1 stage=$2 status=0 elapsed sample
  shift 2
  sample=$(mktemp "${timing}.XXXXXX")
  /usr/bin/time -o "$sample" -f '%e' -q "$@" || status=$?
  elapsed=unavailable
  read -r elapsed < "$sample" || elapsed=unavailable
  printf '%s\t%s\t%s\n' "$stage" "$elapsed" "$status" >> "$timing"
  rm -f "$sample"
  return "$status"
}

# Persist each stage's ODB, DEF, SPEF and final netlist to RECORD/stages as soon as the stage ends.
persist_stage() {
  local work=$1 dest=$2 marker=$3
  mkdir -p "$dest"
  find "$work/results" -type f -newer "$marker" \( -name '*.odb' -o -name '*.def' -o -name '*.spef' \
    -o -name '6_final.v' -o -name '6_final.sdc' \) -exec cp -p -t "$dest" {} +
}

# NW_ROUTE_STEPS runs a subset of the stages; a later job resumes from the results in WORK.
# The formal equivalence steps (LEC_CHECK, SEC_CHECK) are optional netlist checks outside timing and power.
route_stages() {
  local config=$1 work=$2 record=$3 step status marker start
  local cores=${NUM_CORES:-$(nproc)} stages=${NW_STAGE_COPY:-$record/stages}
  export LEC_CHECK=0 SEC_CHECK=0
  local steps=${NW_ROUTE_STEPS:-synth floorplan place cts grt route do-finish}
  if [[ "$steps" == synth* ]]; then
    stage_timing_init "$record/stage-times.tsv"
    : > "$record/route.log"
  else
    # A rerun stage replaces the times an earlier attempt recorded for it.
    for step in $steps; do sed -i -e "/^$step\t/d" -e "/^copy-$step\t/d" "$record/stage-times.tsv"; done
  fi
  marker="$record/.stage-start"
  for step in $steps; do
    touch "$marker"
    timed_stage "$record/stage-times.tsv" "$step" \
      make -C /OpenROAD-flow-scripts/flow DESIGN_CONFIG="$config" WORK_HOME="$work" \
        NUM_CORES="$cores" LEC_CHECK=0 SEC_CHECK=0 "$step" >> "$record/route.log" 2>&1 || {
      status=$?
      persist_stage "$work" "$stages" "$marker"
      rm -f "$marker"
      tail -n 40 "$record/route.log" >&2
      return "$status"
    }
    start=$(date +%s.%N)
    persist_stage "$work" "$stages" "$marker"
    printf 'copy-%s\t%.2f\t0\n' "$step" "$(awk -v a="$start" -v b="$(date +%s.%N)" 'BEGIN{print b-a}')" >> "$record/stage-times.tsv"
  done
  rm -f "$marker"
  [[ " $steps " == *" do-finish "* ]] || return 0
  # The route and final outputs are kept; earlier stage databases are superseded once routing completes.
  find "$stages" -maxdepth 1 -type f ! -name '5_route.odb' ! -name '6_final.*' -delete
}
