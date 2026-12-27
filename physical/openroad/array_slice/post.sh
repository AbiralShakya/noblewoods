# bash post.sh W NAME PERIOD_SLOW PERIOD_TYPICAL   timing at slow and typical, hold at fast, then area and wire by part, of a routed slice
S=$(cd "$(dirname "$0")" && pwd); W=$1; N=$2
or() { docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $S:/s:ro -v $W:/w $1 ${ORFS:-openroad/orfs} /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad -no_init -exit $2; }
or "-e N=$N -e LIBC=slow -e PERIOD=$3" /s/sta.tcl > $W/out/$N/sta_slow.log 2>&1
or "-e N=$N -e LIBC=typ -e PERIOD=$4" /s/sta.tcl > $W/out/$N/sta_typ.log 2>&1
or "-e N=$N -e LIBC=fast -e PERIOD=$4" /s/sta.tcl > $W/out/$N/sta_fast.log 2>&1
or "-e N=$N -e DB=routed" /s/dump.tcl > $W/out/$N/dump.log 2>&1; python3 $S/measure.py $W/out/$N > /dev/null
grep -hE "^CORNER|^worst|^KIND|VIOLATIONS|skew$|ERROR" $W/out/$N/sta_*.log
