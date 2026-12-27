# inside the openroad/orfs image, /s = this folder, /w = work folder: bash synth_bf16.sh NAME C LR NB PERIOD_NS [S]
# ../array_slice/synth.sh with three changes, the same for every BF16 slice: HardFloat is read too; each multiply-add is flattened, so that abc works across HardFloat's modules, while cells and
# the rest keep their hierarchy; adders are Kogge-Stone and abc is asked for 1.5 ns, the synthesis of the stored BF16 cell kbf2 (repro/circuit_corner).
set -e; N=$1; OUT=/w/out/$N; mkdir -p $OUT; L=/OpenROAD-flow-scripts/flow/platforms/nangate45; DU="-dont_use TAPCELL_X1 -dont_use FILLCELL_X1 -dont_use AOI211_X1 -dont_use OAI211_X1"; cd /w
/OpenROAD-flow-scripts/tools/install/yosys/bin/yosys -q -l $OUT/synth.log -p "read_liberty -lib /w/slow.lib; read_liberty -lib /w/sram_slow.lib; read_verilog -sv -DSYNTH -DGATE_MAX=${GATE_MAX:-4096} -I/w /s/slice_bf16.v /w/hf.v; chparam -set C $2 -set LR $3 -set NB $4 -set S ${6:-2} slice
synth -top slice -noabc -extra-map +/choices/kogge-stone.v; flatten =*bf_mac*; rename -top slice; hierarchy -top slice; opt -full; extract_fa -fa; techmap -map $L/cells_adders.v; techmap; opt -fast -purge; dfflibmap -liberty /w/slow.lib $DU; abc -D ${ABCD:-1500} -liberty /w/slow.lib $DU
setundef -zero; hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z; opt_clean -purge; splitnets -ports; write_verilog -noattr -noexpr $OUT/mapped.v; tee -o $OUT/stat.txt stat -top slice -liberty /w/typ.lib"
echo "$N $(tail -30 $OUT/stat.txt | grep -E 'cells|Chip area' | tr -s ' ' | tr '\n' ' ')"
