# PLAN=facing GRT_ONLY=1 bash run_d.sh W NAME R C LR A PERIOD_NS UTIL [place|repair|route|both]   synthesis if there is no netlist yet, then the layout. W: work folder with the libraries (README.md)
S=$(cd "$(dirname "$0")" && pwd); W=$1; N=$2; shift 2; mkdir -p $W/out/$N
D="docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -e PLAN=${PLAN:-facing} -e MARGIN=${MARGIN:-0} -e HOLD_MARGIN=${HOLD_MARGIN:-0.005} -e GRT_ONLY=${GRT_ONLY:-0} -e GATE_MAX=${GATE_MAX:-4096} -v $S:/s:ro -v $W:/w ${ORFS:-openroad/orfs}"
[ -s $W/out/$N/mapped.v ] || $D bash /s/synth.sh $N $1 $2 $3 $4 $5 ${X:-1} || exit 1
$D bash -c "export N=$N R=$1 C=$2 A=$4 PERIOD=$5 UTIL=$6 NEARER=${NEARER:-0} WIDER=${WIDER:-0} STAGE=${7:-both} THREADS=${THREADS:-4}; /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad -no_init -exit /s/flow_d.tcl" >> $W/out/$N/flow_${7:-both}.log 2>&1
grep -E "FLOORPLAN|FIXMUX|BEFORE|PLACED|^STAGE|ERROR" $W/out/$N/flow_${7:-both}.log | tail -16
