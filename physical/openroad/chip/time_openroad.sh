#!/usr/bin/env bash
# ORFS invokes the executable for initialization, synthesis and each flow stage.
set -eu
sample=$(mktemp)
trap 'rm -f "$sample"' EXIT
stage=${STEP_NAME:-${NW_OPENROAD_STEP:-orfs}}
case " $* " in
  *'/noop.tcl '*) stage="${stage}_startup" ;;
  *' -version '*) stage=version ;;
esac
rc=0
/usr/bin/time -q -f '%e\t%U\t%S\t%M' -o "$sample" "$NW_OPENROAD_BIN" "$@" || rc=$?
printf '%s\t%s\t%s\n' "$stage" "$(cat "$sample")" "$rc" >> "$NW_OPENROAD_TIMES"
exit "$rc"
