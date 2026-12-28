# flow.tcl with other floorplans for two macros a column pair: PLAN = facing | sides | stacked (as flow.tcl, the control) (README_D.md); MARGIN=20 repairs slew and capacitance to that margin under the libraries' limits, after placement and again on global-routing parasitics, with the typical library beside slow and fast, HOLD_MARGIN ns (0.005) of hold to spare; GRT_ONLY=1 stops after global routing, overflow allowed and reported.
# Floorplan to routed and extracted, setup at the slow library and hold at the fast one. env: N name, R, C, A, PERIOD ns, UTIL (standard cells), THREADS, WIDER; STAGE place | repair (from the clock tree on, then stop) | route (default both). NEARER um: move clock pins that hang on a farther leaf
set P /OpenROAD-flow-scripts/flow/platforms/nangate45; set OUT /w/out/$::env(N); set_thread_count $::env(THREADS)
set R $::env(R); set C $::env(C); set A $::env(A); set util $::env(UTIL); set stage [expr {[info exists ::env(STAGE)] ? $::env(STAGE) : "both"}]
set ::env(TAP_CELL_NAME) TAPCELL_X1; set ::env(MIN_ROUTING_LAYER) metal2; set ::env(MIN_CLK_ROUTING_LAYER) metal4; set ::env(MAX_ROUTING_LAYER) metal7
proc note {what} { puts "STAGE $what [clock format [clock seconds] -format %H:%M:%S]" }
set hold_margin [expr {[info exists ::env(HOLD_MARGIN)] ? $::env(HOLD_MARGIN) : 0.005}]; set margin [expr {[info exists ::env(MARGIN)] ? $::env(MARGIN) : 0}]; set corners [expr {$margin ? {slow fast typ} : {slow fast}}]; set margins [expr {$margin ? "-slew_margin $margin -cap_margin $margin" : ""}]
proc libs {} { foreach c $::corners { define_scene $c -liberty [list /w/$c.lib /w/sram_$c.lib] } }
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
proc lowdrain {C up} { set o {}; if {!$up} { lappend o "drain_v*" }; foreach p [[ord::get_db_block] getBTerms] { set q [string map {\\ {}} [$p getName]]; if {[regexp {^drain\[(\d+)\]$} $q - i] && ($i >= $C*16) == $up} { lappend o $q } }; return $o }
# the gates that read a macro's data pins, fixed in the row at the middle of the gap, each under its own pin
proc fixmux {list} {
  set b [ord::get_db_block]; set taps {}
  foreach i [$b getInsts] { if {[string match TAPCELL* [[$i getMaster] getName]]} { set x [$i getBBox]; lappend taps [list [$x xMin] [$x yMin] [$x xMax]] } }
  set count 0
  foreach e $list {
    lassign $e m x y; set inst [$b findInst $m]; set rows {}
    foreach r [$b getRows] { set q [$r getBBox]; if {[$q xMin] <= 2000*($x + 10) && [$q xMax] >= 2000*($x + 190)} { lappend rows [list [expr abs([$q yMin] - int(2000*$y))] $r] } }
    set rows [lrange [lsort -integer -index 0 $rows] 0 2]; array unset used; set used(0) {}
    foreach t [$inst getITerms] {
      if {![$t isOutputSignal]} { continue }; set net [$t getNet]; if {$net == "NULL"} { continue }
      set px [expr ([[$t getBBox] xMin] + [[$t getBBox] xMax])/2]
      foreach s [$net getITerms] {
        set g [$s getInst]; if {$g == $inst || [$g isFixed] || [[$g getMaster] isBlock]} { continue }
        set w [[$g getMaster] getWidth]; set done 0
        foreach rr $rows { set r [lindex $rr 1]; set q [$r getBBox]; set gx [expr [$q xMin] + 380*(($px - $w/2 - [$q xMin])/380)]; set gy [$q yMin]; set ok 1
          foreach o $taps { if {[lindex $o 1] == $gy && $gx < [lindex $o 2] + 760 && $gx + $w > [lindex $o 0] - 760} { set ok 0; break } }
          if {$ok} { $g setOrient [$r getOrient]; $g setLocation $gx $gy; $g setPlacementStatus FIRM; lappend taps [list $gx $gy [expr $gx + $w]]; incr count; set done 1; break } }
      }
    }
  }
  puts "FIXMUX $count gates fixed"
}
if {$stage == "repair"} { read_db $OUT/cts_raw.odb; foreach c $corners { read_liberty /w/$c.lib; read_liberty /w/sram_$c.lib }; libs; read_sdc $OUT/block.sdc; source $P/setRC.tcl; set_dont_use {TAPCELL_X1 FILLCELL_X1 AOI211_X1 OAI211_X1} }
if {$stage == "place" || $stage == "both"} {
  read_lef $P/lef/NangateOpenCellLibrary.tech.lef; read_lef $P/lef/NangateOpenCellLibrary.macro.mod.lef; read_lef /w/sram.lef
  foreach c $corners { read_liberty /w/$c.lib; read_liberty /w/sram_$c.lib }
  read_verilog $OUT/mapped.v; link_design slice; libs; constrain $::env(PERIOD); write_sdc -no_timestamp $OUT/block.sdc
  source $P/setRC.tcl; set_dont_use {TAPCELL_X1 FILLCELL_X1 AOI211_X1 OAI211_X1}
  # die: mesh as wide as C square cells, the activation triangle beside it; the sums' macros in one or more columns below, a channel to their left
  set block [ord::get_db_block]; set cells 0.0; set macros {}
  foreach i [$block getInsts] { set m [$i getMaster]; if {[$m isBlock]} { lappend macros [$i getName] } else { set cells [expr $cells + 1e-6*[$m getWidth]*[$m getHeight]/4.0] } }
  set mw 205.96; set mh 232.4; set gapx 14.0; set gapy 21.0; set n [llength $macros]
  set tri [expr $R*($R+1)/2*8*4.6/$util]; set pitch [expr sqrt(($cells/$util - $tri)/($R*$C))]
  set width [expr max($C*$pitch + $tri/($R*$pitch), $mw + 70)]
  if {[info exists ::env(WIDER)]} { set width [expr $width + $::env(WIDER)] }                 ;# um, at the same utilization: a wider channel beside the macros and a lower block
  set plan $::env(PLAN); set gapf 28.0; set gapn 14.0                                          ;# facing: 28 um between pin edges, for the multiplexers; 14 between backs
  set across [expr max(1, int(($width - 60)/($mw + $gapx)))]; set down [expr int(ceil(double($n)/$across))]
  set height [expr ($cells/$util + $n*($mw + $gapx)*($mh + $gapy))/$width]
  set width [expr ceil($width/5.6)*5.6]; set height [expr ceil($height/5.6)*5.6]
  puts "FLOORPLAN cells $cells macros $n pitch $pitch core $width x $height macros $across across $down down"
  initialize_floorplan -die_area "0 0 [expr $width + 11.2] [expr $height + 11.2]" -core_area "5.6 5.6 [expr $width + 5.6] [expr $height + 5.6]" -site FreePDK45_38x28_10R_NP_162NW_34O
  source $P/make_tracks.tcl; set_routing_layers -signal metal2-metal7 -clock metal4-metal7
  proc snap {v} { expr round($v/0.28)*0.28 }
  set k 0; set macros [lsort -dictionary $macros]; set muxat {}
  if {$plan == "facing"} {                                    ;# macros come in pairs (even bank, odd bank); lower one R0, upper one flipped, pins across the gap
    set pairs [expr $n/2]; set pdown [expr int(ceil(double($pairs)/$across))]
    for {set q 0} {$q < $pairs} {incr q} {
      set col [expr $q % $across]; set row [expr $pdown - 1 - $q/$across]
      set x [snap [expr 5.6 + $width - 4 - ($col + 1)*$mw - $col*$gapx]]; set y [snap [expr 7 + $row*(2*$mh + $gapf + $gapn)]]; set y2 [snap [expr $y + $mh + $gapf]]
      place_macro -macro_name [lindex $macros [expr 2*$q]] -location "$x $y" -orientation R0
      place_macro -macro_name [lindex $macros [expr 2*$q + 1]] -location "$x $y2" -orientation MX
      lappend muxat [list [lindex $macros [expr 2*$q]] $x [expr $y + $mh + $gapf/2]]
    }
  } elseif {$plan == "stacked"} {                             ;# as flow.tcl: all one way up, multiplexers where the placer puts them
    foreach m $macros {
      set col [expr $k % $across]; set row [expr $down - 1 - $k / $across]
      place_macro -macro_name $m -location "[snap [expr 5.6 + $width - 4 - ($col + 1)*$mw - $col*$gapx]] [snap [expr 7 + $row*($mh + $gapy)]]" -orientation R0; incr k
    }
  } else {                                                    ;# sides: the first half of the pairs below, the rest above, pins towards the mesh
    set half [expr $n/2]
    foreach m $macros {
      set j [expr $k % $half]; set x [snap [expr 5.6 + $width - 4 - $mw]]
      if {$k < $half} { place_macro -macro_name $m -location "$x [snap [expr 7 + ($half - 1 - $j)*($mh + $gapy)]]" -orientation R0
      } else { place_macro -macro_name $m -location "$x [snap [expr 5.6 + $height - 1.4 - $mh - ($half - 1 - $j)*($mh + $gapy)]]" -orientation MX }
      incr k
    }
  }
  cut_rows -halo_width_x 2 -halo_width_y 2
  set_io_pin_constraint -region left:* -pin_names {act* v s wr first bank addr* wv wg* clk clash}
  set_io_pin_constraint -region top:* -pin_names {wdat*}; set_io_pin_constraint -region bottom:* -pin_names [expr {$plan == "sides" ? [lowdrain $C 0] : "drain*"}]
  if {$plan == "sides"} { set_io_pin_constraint -region top:* -pin_names [lowdrain $C 1] }
  source $P/tapcell.tcl; if {$plan == "facing"} { fixmux $muxat }; source $P/global_connect.tcl; add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {VDD} -power; add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {VSS} -ground
  global_connect; source $P/grid_strategy-M1-M4-M7.tcl; pdngen
  global_placement -skip_io -density [expr $util + 0.06]; place_pins -hor_layers metal5 -ver_layers {metal4 metal6}; note global_place
  global_placement -timing_driven -density [expr $util + 0.06]; note global_place_2
  estimate_parasitics -placement; repair_design {*}$margins; detailed_placement; note detail_place; write_db $OUT/placed.odb
  clock_tree_synthesis -root_buf CLKBUF_X3 -buf_list {CLKBUF_X1 CLKBUF_X2 CLKBUF_X3} -sink_clustering_enable; note cts; write_db $OUT/cts_raw.odb
}
if {$stage != "route" && $stage != "place"} {
  if {[info exists ::env(NEARER)] && $::env(NEARER) > 0} { nearer $::env(NEARER) }
  set_propagated_clock [all_clocks]; estimate_parasitics -placement; both BEFORE_REPAIR
  repair_timing -setup -repair_tns 100; note setup; repair_timing -hold; note hold
  detailed_placement; check_placement; estimate_parasitics -placement; both PLACED; report_design_area; write_db $OUT/cts.odb; write_sdc -no_timestamp $OUT/cts.sdc; note cts_done
}
if {$stage == "route" || $stage == "both"} {
  if {$stage == "route"} { read_db $OUT/cts.odb; foreach c $corners { read_liberty /w/$c.lib; read_liberty /w/sram_$c.lib }; libs; read_sdc $OUT/cts.sdc; source $P/setRC.tcl }
  source $P/fastroute.tcl
  if {$margin} {                                              ;# repair on routed estimates, legalize, reroute what moved; twice, since hold buffers of the first round are loads for the second
    global_route -allow_congestion -congestion_iterations 50; note grt_first; estimate_parasitics -global_routing; both BEFORE_REPAIR_2
    foreach round {1 2} {
      repair_design {*}$margins; global_route -start_incremental -allow_congestion; detailed_placement; global_route -end_incremental -allow_congestion; estimate_parasitics -global_routing; note repair_design_$round
      repair_timing -setup -repair_tns 100; repair_timing -hold -hold_margin $hold_margin; global_route -start_incremental -allow_congestion; detailed_placement; global_route -end_incremental -allow_congestion; estimate_parasitics -global_routing; both ROUND_$round; note repair_timing_$round
    }
    repair_design {*}$margins; global_route -start_incremental -allow_congestion; detailed_placement; global_route -end_incremental -allow_congestion
    check_placement; estimate_parasitics -global_routing; both REPAIRED; report_check_types -max_slew -max_capacitance -violators; report_design_area; write_db $OUT/repaired.odb; write_sdc -no_timestamp $OUT/cts.sdc; note repaired
  }
  global_route {*}[expr {[info exists ::env(GRT_ONLY)] && $::env(GRT_ONLY) ? "-allow_congestion" : ""}] -congestion_report_file $OUT/congestion.rpt -congestion_iterations 50 -verbose; note grt; write_db $OUT/grt.odb
  if {[info exists ::env(GRT_ONLY)] && $::env(GRT_ONLY)} { estimate_parasitics -global_routing; both GLOBAL_ROUTE; exit }
  repair_antennas; detailed_route -output_drc $OUT/drc.rpt -droute_end_iter 40 -verbose 1; note drt
  write_db $OUT/unfilled.odb
  filler_placement {FILLCELL_X1 FILLCELL_X2 FILLCELL_X4 FILLCELL_X8 FILLCELL_X16 FILLCELL_X32}
  write_db $OUT/routed.odb; write_verilog $OUT/routed.v
  define_process_corner -ext_model_index 0 X; extract_parasitics -ext_model_file $P/rcx_patterns.rules; write_spef $OUT/routed.spef
  report_design_area; report_wire_length -net * -summary; note done
}
