# Abstract a routed mesh block for assembly and time its internal paths.
# Run with `openroad -no_init -exit` inside the pinned ORFS image.
# env: NW_RESULTS (6_final.{odb,sdc,spef}), NW_LIBS, NW_ABSTRACT (output stem), NW_OUT (JSON),
#      NW_MAX_ROUTING_LAYER (the block's routing limit)
foreach lib $::env(NW_LIBS) { read_liberty $lib }
set res $::env(NW_RESULTS)
read_db $res/6_final.odb
read_sdc $res/6_final.sdc
read_spef $res/6_final.spef
set_propagated_clock [all_clocks]

# Record exact suffix pairs and physical rectangles from the final routed database.
set nw_report_block_pins 1
source [file join [file dirname [info script]] block_pins.tcl]
proc nw_pin_rectangles {block name} {
  set rectangles {}
  foreach pin [[$block findBTerm $name] getBPins] {
    set status [$pin getPlacementStatus]
    if {$status ni {PLACED FIRM LOCKED FIXED}} {
      error "macro signal pin $name has placement status $status"
    }
    foreach box [$pin getBoxes] {
      lappend rectangles [join [list $status [[$box getTechLayer] getName] \
        [$box xMin] [$box yMin] [$box xMax] [$box yMax]] ,]
    }
  }
  if {[llength $rectangles] == 0} { error "macro signal pin $name has no physical shape" }
  return [join $rectangles {;}]
}
set block [ord::get_db_block]
set pin_file [open [file join [file dirname $::env(NW_OUT)] pin-locations.tsv] w]
puts $pin_file "input\toutput\tinput_rectangles_dbu\toutput_rectangles_dbu\tdbu_per_um"
foreach {in out from to} [nw_block_pin_pairs] {
  foreach {input output} [nw_pair_pins $in $out] {
    puts $pin_file "$input\t$output\t[nw_pin_rectangles $block $input]\t[nw_pin_rectangles $block $output]\t[$block getDbUnitsPerMicron]"
  }
}
close $pin_file

# Boundary model and abstract view, as ORFS's generate_abstract writes them.
set_clock_latency -source 0 [all_clocks]
write_timing_model $::env(NW_ABSTRACT).lib
# The model carries the routed clock tree's insertion delay as min/max_clock_tree_path arcs on the
# clock pin, which the top's clock tree synthesis balances against.
set lib_file [open $::env(NW_ABSTRACT).lib r]
set lib_text [read $lib_file]
close $lib_file
foreach role {min_clock_tree_path max_clock_tree_path} {
  if {![regexp "timing_type : $role;" $lib_text]} {
    error "abstract timing model lacks the clock pin's $role insertion delay"
  }
}
# -bloat_occupied_layers obstructs every layer that carries a routed shape. The top power grid
# reaches the block's power pins from the layer above the routing limit, so no shape may lie there.
write_abstract_lef -bloat_occupied_layers $::env(NW_ABSTRACT).lef
set tech [ord::get_db_tech]
set limit [[$tech findLayer $::env(NW_MAX_ROUTING_LAYER)] getRoutingLevel]
set lef_file [open $::env(NW_ABSTRACT).lef r]
set lef_text [read $lef_file]
close $lef_file
set above {}
foreach {obs body} [regexp -all -inline {\mOBS\M(.*?)\mEND\M} $lef_text] {
  foreach {match name} [regexp -all -inline {LAYER\s+(\S+)\s*;} $body] {
    set layer [$tech findLayer $name]
    if {$layer ne "NULL" && [$layer getRoutingLevel] > $limit && $name ni $above} { lappend above $name }
  }
}
if {[llength $above]} {
  error "routed block has shapes on [join $above {, }], above its routing limit $::env(NW_MAX_ROUTING_LAYER)"
}

# The block's own register-to-register paths, independent of its boundary constraints.
set period [get_property [get_clocks core_clock] period]
set_false_path -from [all_inputs -no_clocks]
set_false_path -to [all_outputs]
set setup [sta::worst_slack_cmd max]
set hold [sta::worst_slack_cmd min]
report_checks -path_delay max -fields {slew cap} > $::env(NW_OUT).internal.txt
set fh [open $::env(NW_OUT) w]
puts $fh [format {{"sdc_period_ns": %.6g, "internal_setup_slack_ns": %.6g, "internal_hold_slack_ns": %.6g, "internal_min_period_ps": %d}} \
  $period [expr {$setup * 1e9}] [expr {$hold * 1e9}] [expr {int(ceil(1000 * ($period - $setup * 1e9)))}]]
close $fh
