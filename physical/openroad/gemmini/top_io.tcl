# Port delays for a mesh top built from MeshBlock macros, sourced by the top's SDC and by
# nw_analyze.tcl (NW_IO_TCL) when it certifies the period.
# A top port is launched or captured beside the block or top-level register it connects to, by a
# register on the same clock branch, so its delay is referenced to the clock arrival at that block's
# or register's clock pin. Referencing the ideal clock port instead would charge every port the top
# clock tree's full insertion delay.
# Before placement a port connects to its block or register directly or through buffers, so
# follow single-input cells from the port's net.
proc nw_block_clock_pin {port} {
  set name [get_full_name $port]
  if {[info exists ::nw_reference($name)]} { return [get_pins $::nw_reference($name)] }
  set net [get_nets -quiet $name]
  set from ""
  for {set depth 0} {$depth < 64 && $net ne ""} {incr depth} {
    set next ""
    foreach pin [get_pins -quiet -of_objects $net] {
      if {[get_full_name $pin] eq $from} { continue }
      set cell [get_cells -of_objects $pin]
      if {[get_property $cell ref_name] eq "MeshBlock"} { return [get_pins [get_full_name $cell]/clock] }
      if {[info exists ::nw_register_clock([get_full_name $cell])]} {
        return [get_pins $::nw_register_clock([get_full_name $cell])]
      }
      set others {}
      foreach other [get_pins -quiet -of_objects $cell] {
        if {[get_full_name $other] ne [get_full_name $pin]} { lappend others $other }
      }
      if {[llength $others] == 1} {
        set next [get_nets -quiet -of_objects [lindex $others 0]]
        set from [get_full_name [lindex $others 0]]
      }
    }
    set net $next
  }
  return ""
}
# A routed design keeps the references the flow resolved, in its written SDC.
proc nw_read_references {sdc} {
  set file [open $sdc r]
  set text [read $file]
  close $file
  set pattern {set_(?:input|output)_delay [^\n]*-reference_pin \[get_pins \{([^\}]+)\}\] \[get_ports \{([^\}]+)\}\]}
  foreach {match pin port} [regexp -all -inline $pattern $text] { set ::nw_reference($port) $pin }
  puts "nw_read_references: [array size ::nw_reference] port references from $sdc"
}
proc nw_port_delays {delay clock} {
  array unset ::nw_register_clock
  foreach pin [all_registers -clock_pins] {
    set ::nw_register_clock([get_full_name [get_cells -of_objects $pin]]) [get_full_name $pin]
  }
  set referenced 0
  set ports 0
  foreach port [concat [all_inputs -no_clocks] [all_outputs]] {
    incr ports
    set command [expr {[get_property $port direction] eq "input" ? "set_input_delay" : "set_output_delay"}]
    set reference [nw_block_clock_pin $port]
    if {$reference eq ""} {
      # A port the walk cannot join to a block keeps the ideal clock reference.
      $command $delay -clock $clock $port
    } else {
      $command $delay -clock $clock -reference_pin $reference $port
      incr referenced
    }
  }
  return [list $referenced $ports]
}
