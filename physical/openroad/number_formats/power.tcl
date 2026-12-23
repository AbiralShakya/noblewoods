set P /OpenROAD-flow-scripts/flow/platforms/nangate45; set OUT $::env(OUT)
read_db $OUT/routed.odb; read_liberty $P/lib/NangateOpenCellLibrary_typical.lib; read_sdc /w/block.sdc; set_propagated_clock [all_clocks]; read_spef $OUT/routed.spef
foreach v {act idle} { read_vcd -scope tb/u/u [expr {[info exists ::env(VCDS)] ? $::env(VCDS) : $OUT}]/$v.vcd; puts "POWER $v"; report_power -digits 6 }
