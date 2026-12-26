# Route one format block on NanGate45, typical corner, at the chip clock (3.138 ns), then sign-off STA, SDF.
set P /OpenROAD-flow-scripts/flow/platforms/nangate45; set OUT $::env(OUT); set top $::env(TOP); set_thread_count [expr {[info exists ::env(THREADS)] ? $::env(THREADS) : 1}]
set ::env(TAP_CELL_NAME) TAPCELL_X1; set ::env(MIN_ROUTING_LAYER) metal2; set ::env(MIN_CLK_ROUTING_LAYER) metal4; set ::env(MAX_ROUTING_LAYER) metal7
read_lef $P/lef/NangateOpenCellLibrary.tech.lef; read_lef $P/lef/NangateOpenCellLibrary.macro.mod.lef
read_liberty $P/lib/NangateOpenCellLibrary_typical.lib
read_verilog $OUT/mapped.v; link_design $top; read_sdc /w/block.sdc
source $P/setRC.tcl; set_dont_use {TAPCELL_X1 FILLCELL_X1 AOI211_X1 OAI211_X1}
initialize_floorplan -utilization 55 -aspect_ratio 1 -core_space 4 -site FreePDK45_38x28_10R_NP_162NW_34O
source $P/make_tracks.tcl; set_routing_layers -signal metal2-metal7 -clock metal4-metal7
place_pins -hor_layers metal5 -ver_layers metal6
source $P/tapcell.tcl; source $P/global_connect.tcl; global_connect; source $P/grid_strategy-M1-M4-M7.tcl; pdngen
global_placement -density 0.62; estimate_parasitics -placement; repair_design; detailed_placement
clock_tree_synthesis -root_buf CLKBUF_X3 -buf_list {CLKBUF_X1 CLKBUF_X2 CLKBUF_X3} -sink_clustering_enable
set_propagated_clock [all_clocks]; estimate_parasitics -placement; repair_timing -setup; repair_timing -hold -hold_margin 0.02
detailed_placement; check_placement
source $P/fastroute.tcl; global_route; repair_antennas; detailed_route -output_drc $OUT/drc.rpt -verbose 0
filler_placement {FILLCELL_X1 FILLCELL_X2 FILLCELL_X4 FILLCELL_X8 FILLCELL_X16 FILLCELL_X32}
write_db $OUT/routed.odb; write_verilog $OUT/routed.v
define_process_corner -ext_model_index 0 X; extract_parasitics -ext_model_file $P/rcx_patterns.rules; write_spef $OUT/routed.spef
read_spef $OUT/routed.spef
puts "RESULT setup"; report_worst_slack -max -digits 4; puts "RESULT hold"; report_worst_slack -min -digits 4
report_design_area; report_cell_usage; write_sdf -digits 4 -no_timestamp $OUT/routed.sdf; puts "FLOW DONE"
