# Read applied geometry and connectivity from the same database used for analysis.
proc chip_bbox {box} {
  return [list [$box xMin] [$box yMin] [$box xMax] [$box yMax]]
}

proc chip_report_checkpoint {path} {
  set digest [lindex [exec sha256sum -- $path] 0]
  puts "NW_CHECKPOINT [file tail $path] $digest"
}

proc write_chip_database {path} {
  set block [ord::get_db_block]
  set file [open $path w]
  puts $file "dbu [$block getDbUnitsPerMicron]"
  puts $file "die [chip_bbox [$block getDieArea]]"
  puts $file "core [chip_bbox [$block getCoreArea]]"
  set stdcells 0
  foreach inst [$block getInsts] {
    if {[[$inst getMaster] isBlock]} {
      puts $file "macro [$inst getName] [chip_bbox [$inst getBBox]]"
      foreach net {VDD VSS} {
        set term [$inst findITerm $net]
        set rectangles 0
        foreach pin [[$term getMTerm] getMPins] {
          incr rectangles [llength [$pin getGeometry]]
        }
        puts $file "power_pin [$inst getName]/$net $rectangles"
      }
    } else {
      incr stdcells
    }
  }
  puts $file "stdcells $stdcells"
  foreach net [$block getNets] {
    set name [$net getName]
    if {[regexp {^n[0-9]+_[0-9]+$} $name]} {
      set terminals {}
      foreach pin [$net getITerms] {
        lappend terminals "[$pin getName]:[$pin getIoType]"
      }
      puts $file "signal $name [join [lsort $terminals] { }]"
    }
    if {[$net getSigType] in {POWER GROUND}} {
      set layers {}
      foreach swire [$net getSWires] {
        foreach box [$swire getWires] {
          if {![$box isVia]} {
            dict set layers [[$box getTechLayer] getName] 1
          }
        }
      }
      puts $file "supply $name [join [lsort [dict keys $layers]] { }]"
    }
  }
  close $file
}
