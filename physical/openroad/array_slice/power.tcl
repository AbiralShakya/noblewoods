# Power of a routed slice from simulated activity, typical library, by instance. env: N, CASES "folder/case ...", PER ns. The netlist with plain names (plain.py), since every net must be found in the VCD.
set P /OpenROAD-flow-scripts/flow/platforms/nangate45; set OUT /w/out/$::env(N)
read_lef $P/lef/NangateOpenCellLibrary.tech.lef; read_lef $P/lef/NangateOpenCellLibrary.macro.mod.lef; read_lef /w/sram.lef; read_liberty /w/typ.lib; read_liberty /w/sram_typ.lib
read_verilog $OUT/plain.v; link_design slice; create_clock -name clk -period $::env(PER) [get_ports clk]; set_propagated_clock [all_clocks]; read_spef $OUT/plain.spef
foreach v $::env(CASES) { read_vcd -scope tb/u/u $OUT/$v.vcd; puts "POWER $v"; report_activity_annotation; report_power -digits 6; report_power -instances [get_cells *] -digits 4 > $OUT/$v.inst }
