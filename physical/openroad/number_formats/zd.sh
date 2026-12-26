# bash zd.sh NAME: the same gate-level run with every cell delay zero (no glitches), then OpenSTA power
cd "$(dirname "$0")"; O=out/$1; mkdir -p $O/zd; k=mesh; [[ $1 = f_* ]] && k=foot
for s in act idle; do x=""; [ $s = idle ] && x=+idle; vvp -n $O/gls.vvp +dir=vec/$1 +vcd=$O/zd/$s.vcd $x > $O/zd/$s.log 2>&1 & done; wait
docker run --rm -e OUT=/w/$O -e VCDS=/w/$O/zd -v $PWD:/w ${ORFS:-openroad/orfs:latest} /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad -no_init -exit /w/power.tcl > $O/zd/power.log 2>&1
echo "$1 $(grep checked $O/zd/act.log)"
