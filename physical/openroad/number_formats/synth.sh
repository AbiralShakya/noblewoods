# inside the ORFS image: bash synth.sh NAME TOP "chparam args"
# YOURS: an RTLIL file read first, with the module the cell instantiates (vlsr/rtl_part.py). ABC_D: delay asked of abc, ps.
set -e; cd /w; OUT=/w/out/$1; mkdir -p $OUT; L=/OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib
DU="-dont_use TAPCELL_X1 -dont_use FILLCELL_X1 -dont_use AOI211_X1 -dont_use OAI211_X1"
/OpenROAD-flow-scripts/tools/install/yosys/bin/yosys -q -l $OUT/synth.log -p "${YOURS:+read_rtlil $YOURS; }read_verilog -sv $2.v; chparam $3 $2; synth -top $2 -noabc; flatten; opt -full; extract_fa -fa; techmap -map /OpenROAD-flow-scripts/flow/platforms/nangate45/cells_adders.v; techmap; opt -fast -purge; dfflibmap -liberty $L $DU; abc -D ${ABC_D:-2600} -liberty $L $DU; setundef -zero; hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z; opt_clean -purge; splitnets -ports; stat -liberty $L; rename -top $2; write_verilog -noattr -noexpr $OUT/mapped.v"
export OUT TOP=$2; openroad=/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad
$openroad -no_init -exit flow.tcl > $OUT/flow.log 2>&1 || { tail -5 $OUT/flow.log; exit 1; }
grep -A1 RESULT $OUT/flow.log | tr '\n' ' '; grep "Design area\|esign area" $OUT/flow.log | tail -1
