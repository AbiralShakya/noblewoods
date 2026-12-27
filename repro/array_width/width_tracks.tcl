# Tracks used and there in each cell of the global router, metal 4 and 6 together. env: N, DB (grt). One line a row of cells: y, then used/capacity
set OUT /w/out/$::env(N); read_db $OUT/$::env(DB).odb; set b [ord::get_db_block]; set g [$b getGCellGrid]; set t [ord::get_db_tech]
set xs [$g getGridX]; set ys [$g getGridY]; set f [open $OUT/tracks.txt w]; puts $f "X $xs"
for {set j 0} {$j < [llength $ys]} {incr j} {
  set line "Y [lindex $ys $j]"
  for {set i 0} {$i < [llength $xs]} {incr i} { set u 0; set c 0; foreach l {metal4 metal6} { set m [$t findLayer $l]; set u [expr $u + [$g getUsage $m $i $j]]; set c [expr $c + [$g getCapacity $m $i $j]] }; append line " $u/$c" }
  puts $f $line
}
close $f
