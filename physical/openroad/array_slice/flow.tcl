# Floorplan to routed and extracted, setup at the slow library and hold at the fast one. env: N name, R, C, A, PERIOD ns, UTIL (standard cells), THREADS, WIDER, FLOOR, CLEAN=1 (every load and slew within the library's limits by 20%, repaired after placement and again on global-route wires); STAGE place | repair (from the clock tree on, then stop) | clean (from the placement on, then as repair) | groute (global routing only) | droute (from there on) | route (default both). NEARER um: move clock pins that hang on a farther leaf
set P /OpenROAD-flow-scripts/flow/platforms/nangate45; set OUT /w/out/$::env(N); set_thread_count $::env(THREADS)
set R $::env(R); set C $::env(C); set A $::env(A); set util $::env(UTIL); set stage [expr {[info exists ::env(STAGE)] ? $::env(STAGE) : "both"}]
set ::env(TAP_CELL_NAME) TAPCELL_X1; set ::env(MIN_ROUTING_LAYER) metal2; set ::env(MIN_CLK_ROUTING_LAYER) metal4; set ::env(MAX_ROUTING_LAYER) metal7
proc note {what} { puts "STAGE $what [clock format [clock seconds] -format %H:%M:%S]" }
proc libs {} { foreach c {slow fast} { define_scene $c -liberty [list /w/$c.lib /w/sram_$c.lib] } }
proc both {what} { puts "$what: setup at slow, hold at fast"; report_worst_slack -max -digits 4; report_worst_slack -min -digits 4; report_tns -max -digits 3; report_tns -min -digits 3 }
proc constrain {p} {
  create_clock -name clk -period $p [get_ports clk]; set_clock_uncertainty -setup 0.05 [get_clocks clk]; set_clock_uncertainty -hold 0.02 [get_clocks clk]
  set in [all_inputs -no_clocks]
  set_input_delay [expr .1*$p] -clock clk $in; set_output_delay [expr .1*$p] -clock clk [all_outputs]
  set_driving_cell -lib_cell BUF_X2 -pin Z $in; set_load 6.4 [all_outputs]
  # The neighbours' clock tree is not here, so edge pins are timed against an ideal clock: no hold there, and nothing is claimed from the output pins
  set_false_path -hold -from $in; set_false_path -to [all_outputs]
}
source /s/nearer.tcl
if {$stage == "repair"} { read_db $OUT/cts_raw.odb; foreach c {slow fast} { read_liberty /w/$c.lib; read_liberty /w/sram_$c.lib }; libs; read_sdc $OUT/block.sdc; source $P/setRC.tcl; set_dont_use {TAPCELL_X1 FILLCELL_X1 AOI211_X1 OAI211_X1} }
if {$stage == "place" || $stage == "both"} {
  read_lef $P/lef/NangateOpenCellLibrary.tech.lef; read_lef $P/lef/NangateOpenCellLibrary.macro.mod.lef; read_lef /w/sram.lef
  foreach c {slow fast} { read_liberty /w/$c.lib; read_liberty /w/sram_$c.lib }
  read_verilog $OUT/mapped.v; link_design slice; libs; constrain $::env(PERIOD); write_sdc -no_timestamp $OUT/block.sdc
  source $P/setRC.tcl; set_dont_use {TAPCELL_X1 FILLCELL_X1 AOI211_X1 OAI211_X1}
  # die: mesh as wide as C square cells, the activation triangle beside it; the sums' macros in one or more columns below, a channel to their left
  set block [ord::get_db_block]; set cells 0.0; set macros {}
  foreach i [$block getInsts] { set m [$i getMaster]; if {[$m isBlock]} { lappend macros [$i getName] } else { set cells [expr $cells + 1e-6*[$m getWidth]*[$m getHeight]/4.0] } }
  set mw 205.96; set mh 232.4; set gapx 14.0; set gapy 21.0; set n [llength $macros]
  set tri [expr $R*($R+1)/2*8*4.6/$util]; set pitch [expr sqrt(($cells/$util - $tri)/($R*$C))]
  set width [expr max($C*$pitch + $tri/($R*$pitch), $mw + 70)]
  if {[info exists ::env(WIDER)]} { set width [expr $width + $::env(WIDER)] }                 ;# um, at the same utilization: a wider channel beside the macros and a lower block
  set across [expr max(1, int(($width - 60)/($mw + $gapx)))]; set down [expr int(ceil(double($n)/$across))]
  set height [expr ($cells/$util + $n*($mw + $gapx)*($mh + $gapy))/$width]
  set width [expr ceil($width/5.6)*5.6]; set height [expr ceil($height/5.6)*5.6]
  puts "FLOORPLAN cells $cells macros $n pitch $pitch core $width x $height macros $across across $down down"
  initialize_floorplan -die_area "0 0 [expr $width + 11.2] [expr $height + 11.2]" -core_area "5.6 5.6 [expr $width + 5.6] [expr $height + 5.6]" -site FreePDK45_38x28_10R_NP_162NW_34O
  source $P/make_tracks.tcl; set_routing_layers -signal metal2-metal7 -clock metal4-metal7
  # FLOOR (default stack): all macros below the mesh. foot: the same, and the bank multiplexers fixed in the gap above their upper macro. split: bank 0 below the mesh, bank 1 above it
  set floor [expr {[info exists ::env(FLOOR)] && $::env(FLOOR) != "" ? $::env(FLOOR) : "stack"}]; array set muxes {}
  proc plain {n} { return [string map {\\ "" \[ < \] >} $n] }                               ;# the brackets of a name are Tcl's too
  proc snap {v} { return [expr round($v/0.28)*0.28] }
  if {$floor == "split"} {
    for {set e 0} {$e < 2} {incr e} {
      set some {}; foreach m [lsort -dictionary $macros] { if {[string match "*g_a<$e>*" [plain $m]]} { lappend some $m } }
      set k 0; foreach m $some { set y [expr {$e ? $height + 4 - ($k + 1)*$mh - $k*$gapy : 7 + ([llength $some] - 1 - $k)*($mh + $gapy)}]
        place_macro -macro_name $m -location "[snap [expr 5.6 + $width - 4 - $mw]] [snap $y]" -orientation [expr {$e ? "MX" : "R0"}]; incr k }
      puts "FLOOR split, end $e: [llength $some] macros"
    }
  } else {
    set k 0
    foreach m [lsort -dictionary $macros] {                   ;# the first column pair nearest to the mesh
      set col [expr $k % $across]; set row [expr $down - 1 - $k / $across]
      set x [snap [expr 5.6 + $width - 4 - ($col + 1)*$mw - $col*$gapx]]; set y [snap [expr 7 + $row*($mh + $gapy)]]
      place_macro -macro_name $m -location "$x $y" -orientation R0; incr k
      if {$floor == "foot" && [regexp {g_s<(\d+)>.*g_a<0>} [plain $m] -> pair]} { set muxes($pair) [list $x [expr $y + $mh]] }
    }
  }
  cut_rows -halo_width_x 2 -halo_width_y 2
  set_io_pin_constraint -region left:* -pin_names {act* v s wr first bank addr* wv wg* clk clash}
  if {$floor == "split"} { set_io_pin_constraint -region right:[expr $height*0.35]-[expr $height*0.65] -pin_names {wdat*} } else { set_io_pin_constraint -region top:* -pin_names {wdat*} }; set_io_pin_constraint -region bottom:* -pin_names {drain*}
  source $P/tapcell.tcl; source $P/global_connect.tcl; add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {VDD} -power; add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {VSS} -ground
  global_connect; source $P/grid_strategy-M1-M4-M7.tcl; pdngen
  if {[array size muxes]} { foreach i [$block getInsts] {     ;# firm while the rest is placed, free to be sized and legalized afterwards
    if {![regexp {g_s<(\d+)>.*mux/g_b<(\d+)>} [plain [$i getName]] -> pair bit]} { continue }
    lassign $muxes($pair) x y
    $i setLocation [expr int(round(($x + 1.4 + 3.1*$bit)*2000/380.0))*380] [expr int(round(($y + 5.6)/1.4) + $bit % 2)*2800]; $i setPlacementStatus FIRM; lappend firm $i
  } }
  if {[info exists firm]} { puts "FLOOR foot: [llength $firm] multiplexers beside their macros" }
  global_placement -skip_io -density [expr $util + 0.06]; place_pins -hor_layers metal5 -ver_layers metal6; note global_place
  global_placement -timing_driven -density [expr $util + 0.06]; note global_place_2
  if {[info exists firm]} { foreach i $firm { $i setPlacementStatus PLACED } }
  estimate_parasitics -placement; repair_design; detailed_placement; note detail_place; write_db $OUT/placed.odb
}
set clean [expr {[info exists ::env(CLEAN)] && $::env(CLEAN) == 1}]
proc limits {what} { puts "LIMITS $what"; report_check_types -max_slew -max_capacitance -max_fanout -violators }
if {$stage == "clean"} { read_db $OUT/placed.odb; foreach c {slow fast} { read_liberty /w/$c.lib; read_liberty /w/sram_$c.lib }; libs; read_sdc $OUT/block.sdc; source $P/setRC.tcl; set_dont_use {TAPCELL_X1 FILLCELL_X1 AOI211_X1 OAI211_X1} }
if {$stage in {place clean both}} {
  if {$clean} { estimate_parasitics -placement; repair_design -slew_margin 20 -cap_margin 20 -verbose; detailed_placement; note limits_1 }
  clock_tree_synthesis -root_buf CLKBUF_X3 -buf_list {CLKBUF_X1 CLKBUF_X2 CLKBUF_X3} -sink_clustering_enable; note cts; write_db $OUT/cts_raw.odb
}
if {$stage in {place clean repair both}} {
  if {[info exists ::env(NEARER)] && $::env(NEARER) > 0} { nearer $::env(NEARER) }
  set_propagated_clock [all_clocks]; estimate_parasitics -placement; both BEFORE_REPAIR
  repair_timing -setup -repair_tns 100; note setup; repair_timing -hold; note hold
  detailed_placement; check_placement; estimate_parasitics -placement; both PLACED; report_design_area; write_db $OUT/cts.odb; write_sdc -no_timestamp $OUT/cts.sdc; note cts_done
}
if {$stage in {route groute droute both}} {
  if {$stage != "both"} { read_db $OUT/[expr {$stage == "droute" ? "grt" : "cts"}].odb; foreach c {slow fast} { read_liberty /w/$c.lib; read_liberty /w/sram_$c.lib }; libs; read_sdc $OUT/cts.sdc; source $P/setRC.tcl }
  if {$stage != "droute"} {
    if {$clean} {
      source $P/fastroute.tcl; global_route -congestion_iterations 50; note grt_1; estimate_parasitics -global_routing
      repair_design -slew_margin 20 -cap_margin 20 -verbose; note limits_2; estimate_parasitics -global_routing
      repair_timing -setup -repair_tns 100; repair_timing -hold; note timing_2
      detailed_placement; check_placement; both REPAIRED; report_design_area; write_db $OUT/clean.odb
    }
    source $P/fastroute.tcl; global_route -congestion_report_file $OUT/congestion.rpt -congestion_iterations 50 -verbose; note grt; write_db $OUT/grt.odb
    if {$stage == "groute"} { exit }
  }
  repair_antennas; detailed_route -output_drc $OUT/drc.rpt -droute_end_iter 40 -verbose 1; note drt
  write_db $OUT/unfilled.odb
  filler_placement {FILLCELL_X1 FILLCELL_X2 FILLCELL_X4 FILLCELL_X8 FILLCELL_X16 FILLCELL_X32}
  write_db $OUT/routed.odb; write_verilog $OUT/routed.v
  define_process_corner -ext_model_index 0 X; extract_parasitics -ext_model_file $P/rcx_patterns.rules; write_spef $OUT/routed.spef
  report_design_area; report_wire_length -net * -summary; note done
}
