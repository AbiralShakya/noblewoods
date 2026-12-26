# bash zeros.sh NAME FMT W GEM TAG DATA   after one.sh: the routed block with other activations, with cell delays and without
# DATA is gauss, zeros:0.5 or relu:0.5 (vectors.py). Results: data/number_formats/int8_zeros.json
set -e; cd "$(dirname "$0")"; n=$1; O=out/$n; V=vec/$n-$5; D=$O/$5; mkdir -p $D/sdf $D/zd
DATA=$6 python3 vectors.py mesh $V $2 $3 $4
for s in act idle; do x=""; [ $s = idle ] && x=+idle
 vvp -n $O/gls.vvp +dir=$V +sdf=$O/ps.sdf +vcd=$D/sdf/$s.vcd $x > $D/sdf/$s.log 2>&1
 vvp -n $O/gls.vvp +dir=$V +vcd=$D/zd/$s.vcd $x > $D/zd/$s.log 2>&1; done
for k in sdf zd; do docker run --rm -e OUT=/w/$O -e VCDS=/w/$D/$k -v $PWD:/w openroad/orfs:latest /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad -no_init -exit /w/power.tcl > $D/$k/power.log 2>&1; done
echo "$n $5 $(grep checked $D/sdf/act.log)"
