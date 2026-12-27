# [MARGIN=30] bash width_slice.sh W A|D|W COLUMNS THREADS   one repaired slice, from synthesis to extracted timing (docs/predictions/array_width.md). W: work folder as in physical/openroad/array_slice/README.md
# WIDER for D: a mesh column as wide as in the 8-column slice, 55.5 um, so that only the number of columns changes. A: 0. W: A in D's shape, the same rule.
H=$(cd "$(dirname "$0")" && pwd); S=$(cd "$H/../../physical/openroad/array_slice" && pwd); W=$1; K=$2; C=$3; T=$4
if [ $K != D ]; then LR=8; A=1; PLAN=stacked; else LR=16; A=2; PLAN=facing; fi
M=${MARGIN:-20}; N=w$K$C; [ $M = 20 ] || N=${N}m$M; mkdir -p $W/out/$N
[ -s $W/out/$N/mapped.v ] || docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $S:/s:ro -v $W:/w openroad/orfs bash /s/synth.sh $N 64 $C $LR $A 6.2 0 || exit 1
WIDER=0; [ $K != A ] && WIDER=$(python3 -I $H/width_wider.py $W/out/$N/mapped.v $W/slow.lib $C)
[ $K$C = D8 ] && WIDER=130
echo "$N WIDER $WIDER $(date -u +%H:%M:%S)" | tee $W/out/$N/chosen.txt
X=0 THREADS=$T PLAN=$PLAN WIDER=$WIDER MARGIN=$M bash $S/run_d.sh $W $N 64 $C $LR $A 6.2 0.60 || exit 1
[ -s $W/out/$N/routed.spef ] || { echo "$N not routed"; exit 1; }
bash $S/post.sh $W $N 6.2 1.9
docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $H:/s:ro -v $W:/w -e N=$N -e DB=grt openroad/orfs /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad -no_init -exit /s/width_tracks.tcl > $W/out/$N/tracks.log 2>&1
(cd $S && python3 collect.py $W $N 64 $C $LR $A 0 6.2) > $W/out/$N/record.json
echo "$N done $(date -u +%H:%M:%S)"
