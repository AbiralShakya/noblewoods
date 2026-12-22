# Place and route the SFU on NanGate45 with OpenROAD; sign-off fixes the failures of the Dec 17-18 GDN tile:
# signal routing metal2-metal7 only (metal8-10 left to the die), repair_design and repair_timing (setup and hold)
# against the slow corner, antenna check and repair, RC extraction for STA and SDF.
set P $::env(PLAT)
set T $::env(TLIB)
set OUT $::env(OUT)
set_thread_count $::env(THREADS)
# ORFS platform scripts read these; metal7 is the top signal and clock layer (metal8-10 belong to the die)
set ::env(TAP_CELL_NAME) TAPCELL_X1
set ::env(MIN_ROUTING_LAYER) metal2
set ::env(MIN_CLK_ROUTING_LAYER) metal4
set ::env(MAX_ROUTING_LAYER) metal7
read_lef $P/lef/NangateOpenCellLibrary.tech.lef
read_lef $P/lef/NangateOpenCellLibrary.macro.mod.lef
# two scenes drive every optimisation, each a whole corner (no mixing of libraries within one check): slow
# (setup-critical) and fast (hold-critical); repair_timing fixes setup and hold over both. All three corners are
# checked again in sta.tcl.
read_liberty $T/Nangate45_slow.lib
read_liberty $T/Nangate45_fast.lib
read_verilog $OUT/sfu_mapped.v
link_design sfu
read_sdc sfu.sdc
define_scene slow -liberty $T/Nangate45_slow.lib
define_scene fast -liberty $T/Nangate45_fast.lib
source $P/setRC.tcl
set_dont_use {TAPCELL_X1 FILLCELL_X1 AOI211_X1 OAI211_X1}
proc stage {n} { puts "=== STAGE $n [clock format [clock seconds] -format %H:%M:%S]" }

stage floorplan
initialize_floorplan -utilization $::env(UTIL) -aspect_ratio 1 -core_space 4 -site FreePDK45_38x28_10R_NP_162NW_34O
source $P/make_tracks.tcl
set_routing_layers -signal metal2-metal7 -clock metal4-metal7
place_pins -hor_layers metal5 -ver_layers metal6
source $P/tapcell.tcl
source $P/global_connect.tcl
global_connect
source $P/grid_strategy-M1-M4-M7.tcl
pdngen

stage place
global_placement -density $::env(DENSITY)
estimate_parasitics -placement
repair_design
repair_tie_fanout LOGIC0_X1/Z
repair_tie_fanout LOGIC1_X1/Z
detailed_placement
check_placement

stage cts
clock_tree_synthesis -root_buf CLKBUF_X3 -buf_list {CLKBUF_X1 CLKBUF_X2 CLKBUF_X3} -sink_clustering_enable
set_propagated_clock [all_clocks]
repair_clock_nets
estimate_parasitics -placement
repair_timing -setup -hold -setup_margin 0.0 -hold_margin 0.02
detailed_placement
check_placement
report_clock_skew -digits 4

stage groute
source $P/fastroute.tcl
global_route -congestion_report_file $OUT/congestion.rpt
estimate_parasitics -global_routing
global_route -start_incremental
repair_design
repair_timing -setup -hold -hold_margin 0.02
detailed_placement
global_route -end_incremental
estimate_parasitics -global_routing
puts "post-groute (slow and fast corners)"; report_wns; report_tns; report_worst_slack -max; report_worst_slack -min

stage antenna
check_antennas -report_file $OUT/antenna_groute.rpt
repair_antennas
check_antennas -report_file $OUT/antenna_groute_after.rpt

stage droute
detailed_route -output_drc $OUT/drc.rpt -verbose 0
check_antennas -report_file $OUT/antenna_droute.rpt
filler_placement {FILLCELL_X1 FILLCELL_X2 FILLCELL_X4 FILLCELL_X8 FILLCELL_X16 FILLCELL_X32}
report_design_area
write_db $OUT/routed.odb
write_def $OUT/routed.def
write_verilog $OUT/routed.v

stage rcx
define_process_corner -ext_model_index 0 X
extract_parasitics -ext_model_file $P/rcx_patterns.rules
write_spef $OUT/routed.spef
stage done
