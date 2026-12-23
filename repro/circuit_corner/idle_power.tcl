# Clock energy of a routed block with still inputs, typical library: pJ a cycle. env: OUT
read_db $::env(OUT)/routed.odb; read_liberty /w/typ.lib; read_sdc $::env(OUT)/block.sdc; create_clock -name clk -period 10 [get_ports clk]; set_propagated_clock [all_clocks]; read_spef $::env(OUT)/routed.spef
set_power_activity -input -activity 0; set_power_activity -global -activity 0; puts "IDLE $::env(OUT) (watts at 100 MHz)"; report_power -digits 6
