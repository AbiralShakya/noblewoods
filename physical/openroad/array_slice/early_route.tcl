# Global routing of the placed block, before the clock tree and timing repair: an early answer. env N; run in the image as run_d.sh does
set ::env(MIN_ROUTING_LAYER) metal2; set ::env(MIN_CLK_ROUTING_LAYER) metal4; set ::env(MAX_ROUTING_LAYER) metal7; set P /OpenROAD-flow-scripts/flow/platforms/nangate45; set OUT /w/out/$::env(N); set_thread_count 2
read_db $OUT/placed.odb; set_routing_layers -signal metal2-metal7 -clock metal4-metal7
source $P/fastroute.tcl; global_route -allow_congestion -congestion_report_file $OUT/early.rpt -congestion_iterations 50 -verbose; puts "EARLY_DONE"
