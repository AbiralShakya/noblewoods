# openroad -exit global_route.tcl   env DIR, DB, MODE=route|read, THREADS; the libraries lie in /libs: tracks and tracks taken in every cell of the global router's grid, by metal (what the router leaves unused and what blocks it count as taken). route: C's failed step again from cts.odb, as flow.tcl does it but overflow allowed
set D $::env(DIR); set P /OpenROAD-flow-scripts/flow/platforms/nangate45; set_thread_count $::env(THREADS)
set ::env(MIN_ROUTING_LAYER) metal2; set ::env(MIN_CLK_ROUTING_LAYER) metal4; set ::env(MAX_ROUTING_LAYER) metal7
if {$::env(MODE) == "route"} {
  read_db $D/$::env(DB).odb; foreach c {slow fast} { read_liberty /libs/$c.lib; read_liberty /libs/sram_$c.lib }
  foreach c {slow fast} { define_scene $c -liberty [list /libs/$c.lib /libs/sram_$c.lib] }; read_sdc $D/cts.sdc; source $P/setRC.tcl
  source $P/fastroute.tcl; global_route -allow_congestion -congestion_report_file $D/again.rpt -congestion_iterations 50 -verbose
  write_db $D/again.odb
} else { read_db $D/$::env(DB).odb }
set b [ord::get_db_block]; set g [$b getGCellGrid]; set t [[ord::get_db] getTech]
set f [open $D/gcells.tsv w]
set u [$b getDbUnitsPerMicron].0; set d [$b getDieArea]
puts $f "D\tdie um\t\[[expr [$d xMax]/$u], [expr [$d yMax]/$u]\]"; puts $f "X\t[$g getGridX]"; puts $f "Y\t[$g getGridY]"
foreach m {metal2 metal3 metal4 metal5 metal6 metal7} { set l [$t findLayer $m]
  set nx [llength [$g getGridX]]; set ny [llength [$g getGridY]]
  for {set j 0} {$j < $ny} {incr j} { set r {}; for {set i 0} {$i < $nx} {incr i} { lappend r "[$g getCapacity $l $i $j]/[$g getUsage $l $i $j]" }; puts $f "$m\t$j\t[join $r " "]" }
}
close $f
set f [open $D/macros.tsv w]; foreach i [$b getInsts] { if {[[$i getMaster] isBlock]} { set x [$i getBBox]; puts $f "[expr [$x xMin]/$u]\t[expr [$x yMin]/$u]\t[expr [$x xMax]/$u]\t[expr [$x yMax]/$u]" } }; close $f
