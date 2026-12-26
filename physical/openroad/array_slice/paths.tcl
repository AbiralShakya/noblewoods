# Worst path of each kind in a stage's database. env: N, DB (placed cts grt routed), LIBC slow typ fast, PERIOD; SPEF=1 with extracted wires, else estimates
set P /OpenROAD-flow-scripts/flow/platforms/nangate45; set OUT /w/out/$::env(N); set c $::env(LIBC)
read_db $OUT/$::env(DB).odb; read_liberty /w/$c.lib; read_liberty /w/sram_$c.lib; read_sdc $OUT/[expr {$::env(DB) == "placed" ? "block" : "cts"}].sdc
if {$::env(DB) != "placed"} { set_propagated_clock [all_clocks] }
if {[info exists ::env(SPEF)]} { read_spef $OUT/routed.spef } else { source $P/setRC.tcl; estimate_parasitics -placement }
set T [expr $::env(PERIOD)]
proc kind {name args} { puts "KIND $name"; if {[catch {report_checks {*}$args -path_delay max -format full -fields {slew cap net} -digits 3} e]} { puts "none: $e" } }
puts "CORNER $c"; report_worst_slack -max -digits 4; report_worst_slack -min -digits 4; report_tns -min -digits 3
kind worst
kind sram_read -from [get_pins -hierarchical *mem/clk0]
kind sram_write -to [get_pins -hierarchical *mem/din0*]
kind sram_address -to [get_pins -hierarchical *mem/addr0*]
kind sram_select -to [get_pins -hierarchical *mem/csb0]
report_clock_skew -setup -digits 4; report_clock_latency -digits 4
