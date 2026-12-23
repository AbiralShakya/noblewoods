# Timing of a routed block at one library. env: OUT, LIBC slow|typ|fast, PERIOD. Writes the delay file at typical for simulation.
read_db $::env(OUT)/routed.odb; read_liberty /w/$::env(LIBC).lib; read_sdc $::env(OUT)/block.sdc; set_propagated_clock [all_clocks]; read_spef $::env(OUT)/routed.spef
puts "CORNER $::env(LIBC) period $::env(PERIOD)"; report_worst_slack -max -digits 4; report_worst_slack -min -digits 4
if {$::env(LIBC) == "slow"} { report_checks -path_delay max -digits 3 }
if {$::env(LIBC) == "typ"} { write_sdf -digits 4 -no_timestamp $::env(OUT)/routed.sdf }
