# ORFS post-route hook. Use the router's live segments and parasitics.
set analysis_start [clock microseconds]
set segment_file "$::env(RESULTS_DIR)/chip-route.segments"
write_global_route_segments $segment_file
set block [ord::get_db_block]
set dbu [[ord::get_db_tech] getDbUnitsPerMicron]
source [file join [file dirname [info script]] chip_database.tcl]
write_chip_database $::env(NW_OUT).routed.tsv
set die [$block getDieArea]
set die_area [expr {double([$die dx]) * [$die dy] / $dbu / $dbu}]
set block_area 0.0
set clock_sinks {}
# Clock network: buffers inserted by CTS and the routed length of every clock net.
set buffers 0; set buffer_area 0.0; set clock_cells {}
set clock_nets [dict create]
foreach net [$block getNets] {
  if {[$net getSigType] eq "CLOCK" || [$net getName] eq "clock"} { dict set clock_nets [$net getName] 1 }
}
foreach inst [$block getInsts] {
  set m [$inst getMaster]
  if {[$m isBlock]} {
    set block_area [expr {$block_area + double([$m getWidth]) * [$m getHeight] / $dbu / $dbu}]
    set pin [$inst findITerm clock]
    if {$pin ne "NULL"} {
      lappend clock_sinks "[$inst getName]/clock"
      puts "NW_CLOCK_PIN [$inst getName]/clock [chip_bbox [$pin getBBox]]"
    }
  }
  if {![$m isBlock]} {
    foreach pin [$inst getITerms] {
      set net [$pin getNet]
      if {$net ne "NULL" && [dict exists $clock_nets [$net getName]]} {
        incr buffers
        lappend clock_cells [$inst getName]
        puts "NW_CLOCK_CELL [$inst getName] [$m getName]"
        set buffer_area [expr {$buffer_area + double([$m getWidth]) * [$m getHeight] / $dbu / $dbu}]
        break
      }
    }
  }
}
# The router's headline adds one GCell per nonzero segment. Sum the
# segments' planar lengths directly so the length can be compared to the model.
set total_wire 0
set clock_wire 0
set path_totals {}
set net_name ""
set segments [open $segment_file r]
while {[gets $segments line] >= 0} {
  if {$line eq "(" || $line eq ")" || $line eq ""} { continue }
  if {[llength $line] == 1} {
    set net_name $line
  } else {
    lassign $line x0 y0 layer0 x1 y1 layer1
    set length [expr {abs($x1 - $x0) + abs($y1 - $y0)}]
    incr total_wire $length
    dict incr path_totals $net_name $length
    if {[dict exists $clock_nets $net_name]} { incr clock_wire $length }
  }
}
close $segments
set evidence [open $::env(NW_OUT).routes.tsv w]
dict for {name length} $path_totals {
  puts $evidence "$name $length"
}
close $evidence
set grid [$block getGCellGrid]
if {$grid eq "NULL"} { error "Global router did not write its GCell grid" }
# Read the routed OpenDB grid through its coordinate-to-index API.
proc chip_grid_boundary {grid method low high index} {
  while {$low < $high} {
    set mid [expr {($low + $high) / 2}]
    if {[$grid $method $mid] < $index} {
      set low [expr {$mid + 1}]
    } else {
      set high $mid
    }
  }
  return $low
}
foreach axis {X Y} method {getXIdx getYIdx} low [list [$die xMin] [$die yMin]] high [list [$die xMax] [$die yMax]] {
  set count [expr {[$grid $method $high] + 1}]
  if {$count < 3} { error "Global router produced fewer than three cells along $axis" }
  set first [chip_grid_boundary $grid $method $low $high 1]
  set second [chip_grid_boundary $grid $method $first $high 2]
  set step [expr {$second - $first}]
  puts "NW_GCELL_$axis [expr {$first - $step}] $count $step"
}
set source [$block findBTerm clock]
set source_pin [lindex [$source getBPins] 0]
puts "NW_CLOCK_SOURCE clock [chip_bbox [$source_pin getBBox]]"
set_propagated_clock [get_clocks core_clock]
report_units
dict for {net _} $clock_nets {
  puts "NW_CLOCK_NET $net"
  report_net -digits 9 $net
}
# Clock-tree power: the inserted buffers with the switching of the nets they drive.
if {[llength $clock_cells]} {
  report_power -instances [get_cells $clock_cells] -digits 9 -format json > $::env(NW_OUT).clock-power.json
}
set p [sta::design_power [sta::cmd_scene]]
set total_w [lindex $p 3]
foreach pin $clock_sinks {
  puts "NW_CLOCK_SINK $pin"
  report_arrival -digits 9 $pin
}
set fh [open $::env(NW_OUT) w]
puts $fh [format {{"clock_buffers": %d, "clock_buffer_area_um2": %.12g, "clock_nets": %d, "total_power_w": %.12g, "die_area_um2": %.12g, "block_area_um2": %.12g, "routed_wire_um": %.12g, "clock_wire_um": %.12g}} \
  $buffers $buffer_area [dict size $clock_nets] $total_w $die_area $block_area \
  [expr {double($total_wire) / $dbu}] [expr {double($clock_wire) / $dbu}]]
close $fh
puts [format {NW_CHIP_ANALYZE_SECONDS %.6f} [expr {([clock microseconds] - $analysis_start) / 1e6}]]

# ORFS saves the database from this same process after the post-route hook.
proc chip_route_checkpoint {command code result operation} {
  if {$code == 0} { chip_report_checkpoint [lindex $command 1] }
}
trace add execution orfs_write_db leave chip_route_checkpoint
