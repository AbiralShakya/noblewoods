# Hold repair on the detailed-routed top, run as the ORFS POST_DETAIL_ROUTE_TCL step before
# filler insertion. Timing uses OpenRCX parasitics extracted from the routed wires, so the hold
# check sees the clock tree's extracted skew. Hold buffers are legalized and routed in the same
# router session, and the layout is extracted again. Rerouting moves wires near the new buffers,
# so the repair repeats on the new extraction until hold is met or NW_HOLD_PASSES is reached.
proc nw_extract_routed {name} {
  if {[catch {define_process_corner -ext_model_index 0 X} message]} { puts "nw_extract_routed: $message" }
  set_extraction_rules_file $::env(RCX_RULES)
  extract_parasitics
  set spef [file join $::env(RESULTS_DIR) $name.spef]
  write_spef $spef
  sta::delete_parasitics
  read_spef $spef
  file delete $spef
  set hold [expr {[sta::worst_slack_cmd min] * 1e9}]
  puts [format "nw_post_route_hold: %s extracted worst hold %.4f ns, setup %.4f ns" $name $hold \
    [expr {[sta::worst_slack_cmd max] * 1e9}]]
  return $hold
}

proc nw_post_route_hold {route_args} {
  set passes [expr {[info exists ::env(NW_HOLD_PASSES)] ? $::env(NW_HOLD_PASSES) : 4}]
  estimate_parasitics -placement
  set hold [nw_extract_routed 5_2_route_hold_0]
  for {set pass 1} {$hold < 0 && $pass <= $passes} {incr pass} {
    repair_timing -hold -setup_margin 0 -hold_margin 0 -verbose
    global_route -start_incremental
    detailed_placement
    check_placement -verbose
    global_route -end_incremental
    detailed_route {*}$route_args
    set hold [nw_extract_routed 5_2_route_hold_$pass]
  }
  if {$hold < 0} { puts "nw_post_route_hold: extracted hold not met after $passes passes" }
}

if {[info exists ::all_args]} { nw_post_route_hold $::all_args }
