# Power of a routed slice from simulated activity, typical library, by part. env: N, CASES "folder/case ...", PER ns
set OUT /w/out/$::env(N)
read_db $OUT/routed.odb; read_liberty /w/typ.lib; read_liberty /w/sram_typ.lib; read_sdc $OUT/cts.sdc; create_clock -name clk -period $::env(PER) [get_ports clk]; set_propagated_clock [all_clocks]; read_spef $OUT/routed.spef
foreach v $::env(CASES) { read_vcd -scope tb/u/u $OUT/$v.vcd; puts "POWER $v"; report_power -digits 6; report_power -instances [get_cells *] -digits 4 > $OUT/$v.inst }
