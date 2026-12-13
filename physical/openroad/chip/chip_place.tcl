# Place the abstract macros in integer DBU. The OpenROAD macro placement
# command takes float coordinates, which lose DBU precision on a large die.
proc place_chip_macros {placements} {
  set block [ord::get_db_block]
  set core [$block getCoreArea]
  set placed {}
  foreach placement $placements {
    lassign $placement name x0 y0 x1 y1
    set inst [$block findInst $name]
    if {$inst eq "NULL" || ![[$inst getMaster] isBlock]} {
      error "Missing macro $name"
    }
    if {$x0 < [$core xMin] || $y0 < [$core yMin] || $x1 > [$core xMax] || $y1 > [$core yMax]} {
      error "Macro $name lies outside the site-aligned core"
    }
    foreach other $placed {
      lassign $other other_name a b c d
      if {min($x1, $c) > max($x0, $a) && min($y1, $d) > max($y0, $b)} {
        error "Macro $name overlaps $other_name"
      }
    }
    $inst setOrient R0
    $inst setLocation $x0 $y0
    set box [$inst getBBox]
    set actual [list [$box xMin] [$box yMin] [$box xMax] [$box yMax]]
    if {$actual ne [list $x0 $y0 $x1 $y1]} {
      error "Macro $name has bounds $actual, expected $x0 $y0 $x1 $y1 in DBU"
    }
    $inst setPlacementStatus LOCKED
    puts "NW_PLACED_DBU $name $actual"
    lappend placed $placement
  }
}
