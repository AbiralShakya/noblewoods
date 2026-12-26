# A routed slice at one library with extracted wires. env: N, LIBC slow typ fast, PERIOD. Typical writes the delays for simulation.
set OUT /w/out/$::env(N); set c $::env(LIBC); set T $::env(PERIOD)
read_db $OUT/routed.odb; read_liberty /w/$c.lib; read_liberty /w/sram_$c.lib; read_sdc $OUT/cts.sdc; set_propagated_clock [all_clocks]; read_spef $OUT/routed.spef
puts "CORNER $c"; report_worst_slack -max -digits 4; report_worst_slack -min -digits 4; report_tns -max -digits 3; report_tns -min -digits 3
proc kind {name args} {
  set s [find_timing_paths {*}$args -path_delay max]
  if {[llength $s]} { set p [lindex $s 0]; puts "KIND $name [format %.4f [get_property $p slack]] from [get_property [get_property $p startpoint] full_name] to [get_property [get_property $p endpoint] full_name]" } else { puts "KIND $name none" }
}
set regs [all_registers -clock_pins]
kind cell_to_cell -from [get_pins g_r*/CK] -to [get_pins g_r*/D]
kind weight_bus -from [get_pins g_ws*/CK] -to [get_pins g_r*/D]
kind sum_return -from [get_pins g_s*.u_top*/CK] -to [get_pins g_r*/D]
kind sram_read -from [get_pins g_s*mem/clk0]
kind sram_write -to [get_pins g_s*mem/din0*]
kind sram_address -to [get_pins g_s*mem/addr0*]
kind sram_select -to [get_pins g_s*mem/csb0]
kind clock_gates -to [get_pins */*/E]
puts "HOLD_VIOLATIONS [llength [find_timing_paths -path_delay min -slack_max 0 -group_path_count 100000 -endpoint_path_count 1]]"
puts "SETUP_VIOLATIONS [llength [find_timing_paths -path_delay max -slack_max 0 -group_path_count 100000 -endpoint_path_count 1]]"
report_clock_skew -setup -digits 4; report_clock_latency -digits 4 
report_checks -path_delay max -format full_clock_expanded -fields {slew cap net} -digits 3
report_check_types -max_slew -max_capacitance -violators > $OUT/drv_$c.rpt
if {$c == "typ"} { write_sdf -digits 4 -no_timestamp $OUT/routed.sdf }
