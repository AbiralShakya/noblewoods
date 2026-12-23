set OUT $::env(OUT); read_db $OUT/routed.odb; read_liberty /w/typ.lib; read_sdc $OUT/block.sdc; create_clock -name clk -period 12 [get_ports clk]; set_propagated_clock [all_clocks]; read_spef $OUT/routed.spef
foreach v {act idle} { read_vcd -scope tb/u/u $::env(V)/$v.vcd; puts "POWER [file tail $::env(V)]/$v"; report_power -digits 6 }
