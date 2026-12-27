# The last lines of ../array_slice/flow_d.tcl again, from repaired.odb: for a run the machine ended in detailed routing. env N, THREADS. Same commands, same options.
set P /OpenROAD-flow-scripts/flow/platforms/nangate45; set OUT /w/out/$::env(N); set_thread_count $::env(THREADS)
set ::env(TAP_CELL_NAME) TAPCELL_X1; set ::env(MIN_ROUTING_LAYER) metal2; set ::env(MIN_CLK_ROUTING_LAYER) metal4; set ::env(MAX_ROUTING_LAYER) metal7
proc note {what} { puts "STAGE $what [clock format [clock seconds] -format %H:%M:%S]" }
read_db $OUT/repaired.odb; foreach c {slow fast typ} { read_liberty /w/$c.lib; read_liberty /w/sram_$c.lib }
foreach c {slow fast typ} { define_scene $c -liberty [list /w/$c.lib /w/sram_$c.lib] }; read_sdc $OUT/cts.sdc; source $P/setRC.tcl; source $P/fastroute.tcl
global_route -congestion_report_file $OUT/congestion.rpt -congestion_iterations 50 -verbose; note grt; write_db $OUT/grt.odb
repair_antennas; detailed_route -output_drc $OUT/drc.rpt -droute_end_iter 40 -verbose 1; note drt
write_db $OUT/unfilled.odb
filler_placement {FILLCELL_X1 FILLCELL_X2 FILLCELL_X4 FILLCELL_X8 FILLCELL_X16 FILLCELL_X32}
write_db $OUT/routed.odb; write_verilog $OUT/routed.v
define_process_corner -ext_model_index 0 X; extract_parasitics -ext_model_file $P/rcx_patterns.rules; write_spef $OUT/routed.spef
report_design_area; report_wire_length -net * -summary; note done
