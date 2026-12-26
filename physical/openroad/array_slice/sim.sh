# bash sim.sh W NAME R C LR A X   gate-level runs of a routed slice (checked sums, activity), then power. Four pieces of work a run, each a steady stretch of whole tiles:
#   idle: only the clock.  load: weights move, the array rests.  few: 2 vectors a tile, a new tile every 8 clocks (experts).  full: 16 vectors a tile at the rate the sums' ports allow.
S=$(cd "$(dirname "$0")" && pwd); W=$1; N=$2; R=$3; C=$4; LR=$5; A=$6; X=${7:-1}; O=$W/out/$N; PER=7000
python3 $S/wrap.py $O $R $C $LR || exit 1
if [ $R = 64 ]; then few="10 2 2 8 1"; else few="17 2 2 8 1"; fi
if [ $A = 1 ]; then full="3 2 16 32 2"; elif [ $R = 64 ]; then full="5 2 16 16 1"; else full="9 2 16 16 1"; fi
build() { iverilog -g2012 -gspecify -DGLS -s tb -P tb.R=$R -P tb.C=$C -P tb.LR=$LR -P tb.A=$A -P tb.XR=$X -P tb.PER=$PER -P tb.B=$2 -P tb.F=$3 -P tb.M=$4 -P tb.P=$5 -P tb.VS=$6 -P tb.LOADX=$7 -P tb.VEC=$8 -P tb.LEN=$9 \
            -o $O/$1.vvp $S/tb_slice.v $O/wrap.v $O/routed.v $S/sram_512x64.v $W/cells.v 2> $O/$1.build.log || head -3 $O/$1.build.log; }
build idle $few 0 0 8 & build load $few 1 0 32 & build few $few 1 1 32 & build full $full 1 1 32 & wait
mkdir -p $O/still $O/glitch
one() { m=$1; k=$2; if [ $m = glitch ]; then a="+sdf=$O/ps.sdf"; fi; vvp -n $O/$k.vvp $a +vcd=$O/$m/$k.vcd > $O/$m.$k.log 2>&1; }
check() { a="+sdf=$O/ps.sdf"; echo "$N $1 with delays: $(vvp -n $O/$1.vvp $a | grep checked)" >> $O/checks.txt; }
rm -f $O/checks.txt; export -f one check; export O N
printf '%s\n' "one still idle" "one still load" "one still few" "one still full" "one glitch few" "one glitch full" "one glitch load" "check few" "check full" | xargs -P ${JOBS:-4} -I{} bash -c '{}'
cat $O/checks.txt; cp $O/still/idle.vcd $O/glitch/idle.vcd
docker run --rm --user $(id -u):$(id -g) -v $S:/s:ro -v $W:/w -e N=$N -e PER=7 -e CASES="still/idle still/load still/few still/full glitch/load glitch/few glitch/full" ${ORFS:-openroad/orfs} /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad -no_init -exit /s/power.tcl > $O/power.log 2>&1
grep -E "POWER|^Total" $O/power.log
