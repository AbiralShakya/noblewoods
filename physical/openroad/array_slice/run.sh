# bash run.sh W NAME R C LR A PERIOD_NS UTIL [place|clean|repair|groute|route|droute|both]   synthesis if there is no netlist yet, then the layout. W: work folder with the libraries (README.md)
S=$(cd "$(dirname "$0")" && pwd); W=$1; N=$2; shift 2; mkdir -p $W/out/$N
D="docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -e GATE_MAX=${GATE_MAX:-4096} -v $S:/s:ro -v $W:/w ${ORFS:-openroad/orfs}"
[ -s $W/out/$N/mapped.v ] || $D bash /s/synth.sh $N $1 $2 $3 $4 $5 ${X:-1} || exit 1
$D bash -c "export N=$N R=$1 C=$2 A=$4 PERIOD=$5 UTIL=$6 CLEAN=${CLEAN:-0} NEARER=${NEARER:-0} WIDER=${WIDER:-0} FLOOR=${FLOOR:-stack} STAGE=${7:-both} THREADS=${THREADS:-4}; /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad -no_init -exit /s/flow.tcl" >> $W/out/$N/flow_${7:-both}.log 2>&1
grep -E "FLOORPLAN|^STAGE|ERROR" $W/out/$N/flow_${7:-both}.log | tail -16
