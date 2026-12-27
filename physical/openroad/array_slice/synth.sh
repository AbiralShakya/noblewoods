# inside the openroad/orfs image, /s = this folder, /w = work folder: bash synth.sh NAME R C LR A PERIOD_NS [X]   (GATE_MAX: most flip-flops behind a clock gate)
# Each module is mapped once and the hierarchy kept in the netlist, so that OpenROAD's flat names still say what a gate belongs to.
set -e; N=$1; OUT=/w/out/$N; mkdir -p $OUT; L=/OpenROAD-flow-scripts/flow/platforms/nangate45; DU="-dont_use TAPCELL_X1 -dont_use FILLCELL_X1 -dont_use AOI211_X1 -dont_use OAI211_X1"
/OpenROAD-flow-scripts/tools/install/yosys/bin/yosys -q -l $OUT/synth.log -p "read_liberty -lib /w/slow.lib; read_liberty -lib /w/sram_slow.lib; read_verilog -sv -DSYNTH -DGATE_MAX=${GATE_MAX:-4096} /s/slice.v; chparam -set R $2 -set C $3 -set LR $4 -set A $5 -set X ${7:-1} slice
synth -top slice -noabc; opt -full; extract_fa -fa; techmap -map $L/cells_adders.v; techmap; opt -fast -purge; dfflibmap -liberty /w/slow.lib $DU; abc -D $(awk "BEGIN{print int($6*830)}") -liberty /w/slow.lib $DU
setundef -zero; hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z; opt_clean -purge; splitnets -ports; rename -top slice; tee -o $OUT/stat.txt stat -top slice -liberty /w/typ.lib; write_verilog -noattr -noexpr $OUT/mapped.v"
echo "$N $(tail -30 $OUT/stat.txt | grep -E 'cells|Chip area' | tr -s ' ' | tr '\n' ' ')"
