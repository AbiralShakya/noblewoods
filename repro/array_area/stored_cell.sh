#!/bin/sh
# Synthesis of the stored 8 x 8 blocks' cells, with their hierarchy kept and dissolved (docs/results/array_area.md): um2 a cell. Two minutes on 8 cores; docker with openroad/orfs.
#   bash repro/array_area/stored_cell.sh WORK        WORK holds hf.v and HardFloat's .vi files (physical/openroad/array_slice_bf16/README.md; recFNToRecFN.v is needed too)
# 2 x 2 cells, typical library, the recipe of physical/openroad/array_slice_bf16/synth_bf16.sh (Kogge-Stone adders, abc at 1.5 ns). Nothing is placed or routed.
set -e
W=$(realpath "$1"); cp "$(dirname "$0")/stored_cell.v" "$(dirname "$0")/../circuit_corner/bf16_mesh.v" "$W/"; mkdir -p "$W/out"
cat > "$W/inside.sh" <<'I'
n=$1; top=$2; flat=$3; shift 3; L=/OpenROAD-flow-scripts/flow/platforms/nangate45; lib=$L/lib/NangateOpenCellLibrary_typical.lib
DU="-dont_use TAPCELL_X1 -dont_use FILLCELL_X1 -dont_use AOI211_X1 -dont_use OAI211_X1"; [ "$flat" = 1 ] && F="flatten;" || F=""
/OpenROAD-flow-scripts/tools/install/yosys/bin/yosys -q -p "read_liberty -lib $lib; read_verilog -sv -I/w /w/stored_cell.v /w/hf.v /w/bf16_mesh.v; hierarchy -top $top $*; $F
synth -noabc -extra-map +/choices/kogge-stone.v; opt -full; extract_fa -fa; techmap -map $L/cells_adders.v; techmap; opt -fast -purge; dfflibmap -liberty $lib $DU; abc -D 1500 -liberty $lib $DU
opt_clean -purge; tee -o /w/out/$n.txt stat -liberty $lib" > /dev/null 2>&1
awk -v n="$n" -v d="$([ "${top#part}" = "$top" ] && echo 4 || echo 1)" '/Chip area for/ {a = $NF} /sequential elements/ {split($0, x, "elements: "); s = x[2] + 0} END {printf "%-34s %7.0f um2, of which registers %5.0f\n", n, a / d, s / d}' /w/out/$n.txt
I
run() { docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$W:/w" "${ORFS:-openroad/orfs}" bash /w/inside.sh "$@"; }
c() { echo "-chparam FMT $1 -chparam CHAIN $2 -chparam N 2"; }
run bf16_as_stored_hierarchy_kept MeshBlock 0 $(c 1 1) & run bf16_dissolved MeshBlock 1 $(c 1 1) & run bf16_dissolved_weights_on_a_bus MeshBlock 1 $(c 1 0) &
run int8_dissolved MeshBlock 1 $(c 0 1) & run int8_dissolved_weights_on_a_bus MeshBlock 1 $(c 0 0) & run our_bf16_cell bf16_mesh 1 &
run part_24x24_and_add part_mul24 1 & run part_8x8_and_add part_mul8 1 & wait
