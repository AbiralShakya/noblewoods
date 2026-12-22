# Sign-off STA at one corner on the routed design with extracted parasitics; writes the SDF with wire delays.
read_db $::env(OUT)/routed.odb
read_liberty $::env(LIB)
read_sdc sfu.sdc
set_propagated_clock [all_clocks]
read_spef $::env(OUT)/routed.spef
puts "CORNER $::env(CORNER)"
report_checks -path_delay max -format full_clock_expanded -digits 3
report_checks -path_delay min -format full_clock_expanded -digits 3
puts "setup:"; report_worst_slack -max -digits 4; report_wns -digits 4; report_tns -digits 4
puts "hold:"; report_worst_slack -min -digits 4; report_tns -min -digits 4
report_checks -path_delay max -format end -group_path_count 10 -digits 3
report_check_types -max_slew -max_capacitance -max_fanout -violators
report_clock_skew -digits 4
report_power -digits 6
write_sdf -digits 4 -no_timestamp $::env(OUT)/routed_$::env(CORNER).sdf
