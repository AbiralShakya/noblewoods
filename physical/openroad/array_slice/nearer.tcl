# clock pins hung on a leaf buffer more than LIMIT um away go to the nearest leaf instead
proc nearer {limit} {
  set b [ord::get_db_block]; set leaves {}; set far {}
  foreach i [$b getInsts] {
    if {![string match clkbuf_* [$i getName]]} { continue }
    set net [[$i findITerm Z] getNet]; if {$net == "NULL"} { continue }
    set q [$i getLocation]; set x [lindex $q 0]; set y [lindex $q 1]; set leaf 0
    foreach t [$net getITerms] {
      if {[$t isOutputSignal 0]} { continue }; set s [$t getInst]; if {[string match clkbuf_* [$s getName]]} { continue }
      set leaf 1; set p [$s getLocation]; if {(abs([lindex $p 0]-$x)+abs([lindex $p 1]-$y))/2000.0 > $limit} { lappend far $t }
    }
    if {$leaf} { lappend leaves [list $x $y $net] }
  }
  foreach t $far {
    set p [[$t getInst] getLocation]; set best 1e12; foreach l $leaves { set d [expr abs([lindex $p 0]-[lindex $l 0])+abs([lindex $p 1]-[lindex $l 1])]; if {$d < $best} { set best $d; set to [lindex $l 2] } }
    $t disconnect; $t connect $to
  }
  puts "NEARER [llength $far] clock pins moved to the nearest of [llength $leaves] leaves"
}
