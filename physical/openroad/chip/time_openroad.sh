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
if /usr/bin/time --version 2>&1 | grep -q GNU; then
  /usr/bin/time -q -f '%e\t%U\t%S\t%M' -o "$sample" "$NW_OPENROAD_BIN" "$@" || rc=$?
else
  # BSD time (macOS): no -f/-q; -l -p -o gives real/user/sys and the peak RSS in bytes (reported here in KiB, as %M).
  raw=$(mktemp)
  /usr/bin/time -l -p -o "$raw" "$NW_OPENROAD_BIN" "$@" || rc=$?
  awk '/^real/{e=$2} /^user/{u=$2} /^sys/{s=$2} /maximum resident set size/{m=int($1/1024)}
       END{printf "%s\t%s\t%s\t%s", e, u, s, m}' "$raw" > "$sample"
  rm -f "$raw"
fi
printf '%s\t%s\t%s\n' "$stage" "$(cat "$sample")" "$rc" >> "$NW_OPENROAD_TIMES"
exit "$rc"
