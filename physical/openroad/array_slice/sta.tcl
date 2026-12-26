# A routed slice at one library with extracted wires. env: N, LIBC slow typ fast, PERIOD (what the clock is set to here, near the one expected, so that whole and half clocks can be told apart). Typical writes the delays for simulation.
set OUT /w/out/$::env(N); set c $::env(LIBC); set T $::env(PERIOD)
read_db $OUT/routed.odb; read_liberty /w/$c.lib; read_liberty /w/sram_$c.lib; read_sdc $OUT/cts.sdc; set_propagated_clock [all_clocks]; read_spef $OUT/routed.spef
create_clock -name clk -period $T [get_ports clk]; set_propagated_clock [all_clocks]; puts "CORNER $c PERIOD $T"; report_worst_slack -max -digits 4; report_worst_slack -min -digits 4; report_tns -max -digits 3; report_tns -min -digits 3
# worst slack between groups of instances; names are the netlist's, matched here since they hold brackets
proc pick {re} { set r {}; foreach i [get_cells *] { if {[regexp $re [get_full_name $i]]} { lappend r $i } }; return $r }
proc kind {name args} {
  set s [find_timing_paths {*}$args -path_delay max]
  if {[llength $s]} { set p [lindex $s 0]; puts "KIND $name [format %.4f [get_property $p slack]] from [get_full_name [get_property $p startpoint]] to [get_full_name [get_property $p endpoint]]" } else { puts "KIND $name none" }
}
set cells [pick {^g_r}]; set load [pick {^g_ws}]; set top [pick {^g_s.*u_top}]; set mem [pick {^g_s.*mem$}]; set feed [pick {^feed}]
if {[llength $cells]} {
  kind cell_to_cell -from $cells -to $cells; kind weight_bus -from $load -to $cells; kind sum_return -from $top -to $cells; kind activation -from $feed -to $cells
  kind sram_read -from $mem; kind sram_write_address_select -to $mem; kind into_loader -to $load; kind into_feeder -to $feed
}
puts "HOLD_VIOLATIONS [llength [find_timing_paths -path_delay min -slack_max 0 -group_path_count 100000 -endpoint_path_count 1]]"
puts "SETUP_VIOLATIONS [llength [find_timing_paths -path_delay max -slack_max 0 -group_path_count 100000 -endpoint_path_count 1]]"
report_clock_skew -setup -digits 4; report_clock_latency -digits 4 
report_checks -path_delay max -format full_clock_expanded -fields {slew cap net} -digits 3
report_check_types -max_slew -max_capacitance -violators > $OUT/drv_$c.rpt
if {$c == "typ"} { write_sdf -digits 4 -no_timestamp $OUT/routed.sdf }
