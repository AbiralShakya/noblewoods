# Pins of an assembled mesh, on the same sides as its blocks' pins.
proc nw_pins {prefix} {
  set names {}
  foreach bterm [[ord::get_db_block] getBTerms] {
    set name [$bterm getName]
    if {[string first $prefix $name] == 0} { lappend names $name }
  }
  return [lsort $names]
}
set_io_pin_constraint -pin_names [nw_pins io_in_a_] -region left:*
set_io_pin_constraint -region top:* -pin_names [concat [nw_pins io_in_b_] [nw_pins io_in_d_] \
  [nw_pins io_in_control_] [nw_pins io_in_id_] [nw_pins io_in_last_] [nw_pins io_in_valid_] \
  [nw_pins clock] [nw_pins reset]]
set_io_pin_constraint -pin_names [nw_pins io_out_] -region bottom:*
