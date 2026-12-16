# Pair opposing pins by the numeric flattened lane/member/bit name.
proc nw_pins {prefix} {
  set names {}
  foreach bterm [[ord::get_db_block] getBTerms] {
    set name [$bterm getName]
    if {[string first $prefix $name] == 0} { lappend names $name }
  }
  return [lsort -dictionary $names]
}

proc nw_block_pin_pairs {} {
  return {
    io_in_a_ io_out_a_ left right
    io_in_b_ io_out_b_ top bottom
    io_in_d_ io_out_c_ top bottom
    io_in_control_ io_out_control_ top bottom
    io_in_id_ io_out_id_ top bottom
    io_in_last_ io_out_last_ top bottom
    io_in_valid_ io_out_valid_ top bottom
  }
}

proc nw_pair_pins {in out} {
  set inputs [nw_pins $in]
  set outputs [nw_pins $out]
  if {[llength $inputs] == 0 || [llength $inputs] != [llength $outputs]} {
    error "block pins $in ([llength $inputs]) and $out ([llength $outputs]) do not pair up; check the elaborated macro interface"
  }
  set mirrored {}
  foreach name $inputs {
    set partner $out[string range $name [string length $in] end]
    if {[lsearch -exact $outputs $partner] < 0} { error "no output pin faces $name" }
    lappend mirrored $name $partner
  }
  return $mirrored
}

if {![info exists nw_report_block_pins]} {
  set mirrored {}
  foreach {in out from to} [nw_block_pin_pairs] {
    lappend mirrored {*}[nw_pair_pins $in $out]
    set_io_pin_constraint -pin_names [list ${in}*] -region $from:*
    set_io_pin_constraint -pin_names [list ${out}*] -region $to:*
  }
  set_io_pin_constraint -mirrored_pins $mirrored
  set_io_pin_constraint -pin_names [concat [nw_pins clock] [nw_pins reset]] -region top:*
}
