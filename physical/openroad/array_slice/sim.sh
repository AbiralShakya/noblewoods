# bash sim.sh W NAME R C LR A X   gate-level runs of a routed slice (checked sums, activity), then power. Four pieces of work a run, each a steady stretch of whole tiles:
#   idle: only the clock.  load: weights move, the array rests.  few: 2 vectors a tile, a new tile every 8 clocks (experts).  full: 16 vectors a tile at the rate the sums' ports allow.
S=$(cd "$(dirname "$0")" && pwd); W=$1; N=$2; R=$3; C=$4; LR=$5; A=$6; X=${7:-1}; O=$W/out/$N; PER=7000
python3 $S/wrap.py $O $R $C $LR || exit 1
if [ $R = 64 ]; then few="+B=10 +F=2 +M=2 +P=8 +VS=1"; else few="+B=17 +F=2 +M=2 +P=8 +VS=1"; fi
if [ $A = 1 ]; then full="+B=3 +F=2 +M=16 +P=32 +VS=2"; elif [ $R = 64 ]; then full="+B=5 +F=2 +M=16 +P=16 +VS=1"; else full="+B=9 +F=2 +M=16 +P=16 +VS=1"; fi
iverilog -g2012 -gspecify -DGLS -s tb -P tb.R=$R -P tb.C=$C -P tb.LR=$LR -P tb.A=$A -P tb.XR=$X -P tb.PER=$PER -o $O/gls.vvp $S/tb_slice.v $O/wrap.v $O/routed.v $S/sram_512x64.v $W/cells.v > $O/gls.build.log 2>&1 || { head -3 $O/gls.build.log; exit 1; }
mkdir -p $O/still $O/glitch; rm -f $O/checks.txt
one() { m=$1; k=$2; shift 2; [ $m = glitch ] && set -- "$@" +sdf=$O/ps.sdf; vvp -n $O/gls.vvp "$@" +vcd=$O/$m/$k.vcd > $O/$m.$k.log 2>&1; }
check() { k=$1; shift; echo "$N $k with delays: $(vvp -n $O/gls.vvp "$@" +sdf=$O/ps.sdf | grep checked)" >> $O/checks.txt; }
export -f one check; export O N
printf '%s\n' "one still idle $few +LOADX=0 +VEC=0 +LEN=8" "one still load $few +VEC=0" "one still few $few" "one still full $full" "one glitch few $few" "one glitch full $full" "one glitch load $few +VEC=0" "check few $few" "check full $full" | xargs -P ${JOBS:-2} -I{} bash -c '{}'
cat $O/checks.txt; cp $O/still/idle.vcd $O/glitch/idle.vcd
docker run --rm --user $(id -u):$(id -g) -v $S:/s:ro -v $W:/w -e N=$N -e PER=7 -e CASES="still/idle still/load still/few still/full glitch/load glitch/few glitch/full" ${ORFS:-openroad/orfs} /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad -no_init -exit /s/power.tcl > $O/power.log 2>&1
grep -E "POWER|^Total" $O/power.log
