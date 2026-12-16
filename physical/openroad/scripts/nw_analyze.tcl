# nw_analyze.tcl -- read a routed ORFS design (6_final.odb/.sdc/.spef) and write a JSON record of
# area, cell counts, timing and power. Run inside the ORFS image with `openroad -no_init -exit`.
#
# env:
#   NW_RESULTS  directory holding 6_final.{odb,sdc,spef}
#   NW_LIBS     liberty file(s), space separated
#   NW_OUT      JSON file to write
#   NW_PERIOD   (optional) clock period, in the liberty time unit, to analyse power at; default = the SDC period
#   NW_TIME_UNIT_NS (optional) liberty time unit in ns (1 for nangate45, 0.001 for asap7); default 1
#   NW_VCD      (optional) VCD file to annotate switching activity (else OpenSTA vectorless defaults)
#   NW_SCOPE    (optional) VCD scope of the design instance, e.g. tb_sa/dut
#   NW_STAGE    (optional) "final" (default: 6_final.odb + OpenRCX SPEF of the detailed-routed layout) or
#               "grt" (5_1_grt.odb, i.e. after CTS and global routing, with placement-based RC estimates
#               from the platform's setRC.tcl: used only where detailed routing did not finish, and
#               labelled as such in every output)
#   NW_IO_TCL   (optional) Tcl file defining nw_port_delays DELAY CLOCK, used for the port delays
#               when certifying the period (default: every port referenced to the ideal clock)
#   NW_PLATFORM_DIR (required for NW_STAGE=grt) platform directory holding setRC.tcl
#
# Power groups follow OpenSTA's report_power: sequential, combinational, clock (clock-network
# cells), each split into internal, switching, leakage [W]. Parasitics are the OpenRCX SPEF that
# ORFS extracted from the detailed-routed layout.

proc jstr {s} { return "\"[string map {\\ \\\\ \" \\\"} $s]\"" }
proc jnum {x} { if {$x eq "" || [string is double -strict $x] == 0} { return "null" } ; return [format %.6g $x] }

set res $::env(NW_RESULTS)
foreach lib $::env(NW_LIBS) { read_liberty $lib }
set stage "final"
if {[info exists ::env(NW_STAGE)] && $::env(NW_STAGE) ne ""} { set stage $::env(NW_STAGE) }
if {$stage eq "grt"} {
  read_db $res/5_1_grt.odb
  read_sdc $res/5_1_grt.sdc
} else {
  read_db $res/6_final.odb
  read_sdc $res/6_final.sdc
}
set tu 1.0
if {[info exists ::env(NW_TIME_UNIT_NS)] && $::env(NW_TIME_UNIT_NS) ne ""} { set tu $::env(NW_TIME_UNIT_NS) }
set sdc_period [expr {[get_property [get_clocks core_clock] period] * $tu}]   ;# ns
if {$stage eq "grt"} {
  source $::env(NW_PLATFORM_DIR)/setRC.tcl
  estimate_parasitics -placement
  set parasitics "placement-based estimate (estimate_parasitics -placement, platform setRC.tcl) on 5_1_grt.odb"
  if {[info exists ::env(NW_WRITE_NETLIST)] && $::env(NW_WRITE_NETLIST) ne ""} {
    set phys {}
    foreach lib [[ord::get_db] getLibs] {
      foreach m [$lib getMasters] {
        if {[regexp {SPACER|WELLTAP|ANTENNA|ENDCAP} [$m getType]] || [regexp {^(FILLCELL|FILLER|TAPCELL|DECAP)} [$m getName]]} {
          lappend phys [$m getName]
        }
      }
    }
    write_verilog -remove_cells $phys $::env(NW_WRITE_NETLIST)
  }
} else {
  read_spef $res/6_final.spef
  set parasitics "OpenRCX SPEF of the detailed-routed layout (6_final.spef)"
}

# ---------------- timing at the SDC (flow target) period ----------------
# the sta:: API returns seconds; SDC periods are in the liberty time unit (ns)
set wns [expr {[sta::worst_slack_cmd max] * 1e9}]
set tns [expr {[sta::total_negative_slack_cmd max] * 1e9}]
set whs [expr {[sta::worst_slack_cmd min] * 1e9}]
set achieved [expr {$sdc_period - $wns}]
# Vector slices use proportional IO delays. Recheck the actual constraints at
# each candidate period and retain the fastest setup- and hold-clean ps point.
set certified {}
if {[info exists ::env(NW_CERTIFY_PS)] || [info exists ::env(NW_VECTOR_IO)]} {
  if {[info exists ::env(NW_IO_TCL)] && $::env(NW_IO_TCL) ne ""} {
    source $::env(NW_IO_TCL)
    if {[llength [info procs nw_read_references]] && $stage ne "grt"} { nw_read_references $res/6_final.sdc }
  }
  proc constrain_period {period} {
    set port clk
    if {[info exists ::env(NW_CLOCK_PORT)]} {set port $::env(NW_CLOCK_PORT)}
    create_clock -name core_clock -period $period [get_ports $port]
    set clk [get_clocks core_clock]
    if {[info exists ::env(NW_IO_TCL)] && $::env(NW_IO_TCL) ne ""} {
      nw_port_delays [expr {$period * 0.2}] $clk
    } else {
      set_input_delay [expr {$period * 0.2}] -clock $clk [all_inputs -no_clocks]
      set_output_delay [expr {$period * 0.2}] -clock $clk [all_outputs]
    }
    set_propagated_clock $clk
  }
}
if {[info exists ::env(NW_CERTIFY_PS)]} {
  set high [expr {int(ceil(1000 * max($achieved, $sdc_period)))}]
  set low 0
  while {1} {
    constrain_period [expr {$high / 1000.0}]
    if {[sta::worst_slack_cmd max] >= 0 && [sta::worst_slack_cmd min] >= 0} { break }
    if {$high >= 4 * $sdc_period * 1000} { error "No setup- and hold-clean vector period" }
    set high [expr {$high + max(1, int(ceil(-1000 * [sta::worst_slack_cmd max] * 1e9)))}]
    if {[sta::worst_slack_cmd max] >= 0} { set high [expr {$high * 2}] }
  }
  while {$high - $low > 1} {
    set mid [expr {($high + $low) / 2}]
    constrain_period [expr {$mid / 1000.0}]
    if {[sta::worst_slack_cmd max] >= 0 && [sta::worst_slack_cmd min] >= 0} {
      set high $mid
    } else {
      set low $mid
    }
  }
  set certified [expr {2 * (($high + 1) / 2)}]
  constrain_period [expr {$certified / 1000.0}]
  set cert_setup [expr {[sta::worst_slack_cmd max] * 1e9}]
  set cert_hold [expr {[sta::worst_slack_cmd min] * 1e9}]
  if {$cert_setup < 0 || $cert_hold < 0} { error "Vector period failed STA recheck" }
  check_setup -verbose > $::env(NW_OUT).setup.txt
  report_checks -path_delay min_max -fields {slew fanout cap} > $::env(NW_OUT).paths.txt
}

# ---------------- area and cell counts ----------------
set block [ord::get_db_block]
set dbu [[ord::get_db_tech] getDbUnitsPerMicron]
set core [ord::get_db_core]
set core_area [expr {double([$core dx]) * [$core dy] / $dbu / $dbu}]
set die [$block getDieArea]
set die_area [expr {double([$die dx]) * [$die dy] / $dbu / $dbu}]
set a_logic 0.0; set a_seq 0.0; set a_clk 0.0; set a_phys 0.0; set a_buf 0.0
set a_macro 0.0; set n_macro 0
set n_logic 0; set n_seq 0; set n_clk 0; set n_phys 0; set n_buf 0
foreach inst [$block getInsts] {
  set m [$inst getMaster]
  set a [expr {double([$m getWidth]) * [$m getHeight] / $dbu / $dbu}]
  set mname [$m getName]
  set iname [$inst getName]
  # physical-only cells (fill, decap, tap, antenna, endcap) by LEF class or name: Nangate45 FILLCELL_*/
  # TAPCELL_X1, ASAP7 FILLER*/DECAP*/TAPCELL*
  set mtype [$m getType]
  if {[regexp {SPACER|WELLTAP|ANTENNA|ENDCAP} $mtype] || [regexp {^(FILLCELL|FILLER|TAPCELL|DECAP|ANTENNA)} $mname]} {
    set a_phys [expr {$a_phys + $a}]; incr n_phys; continue
  }
  if {[string match BLOCK* $mtype]} {
    set a_macro [expr {$a_macro + $a}]; incr n_macro; continue
  }
  set a_logic [expr {$a_logic + $a}]; incr n_logic
  if {[$m isSequential]} { set a_seq [expr {$a_seq + $a}]; incr n_seq }
  if {[regexp {^clkbuf|^clkload|^clknet} $iname]} { set a_clk [expr {$a_clk + $a}]; incr n_clk } elseif {[regexp {^(BUF|INV|CLKBUF)} $mname]} { set a_buf [expr {$a_buf + $a}]; incr n_buf }
}

# ---------------- power ----------------
set period $sdc_period
if {$certified ne ""} { set period [expr {$certified / 1000.0}] }
if {[info exists ::env(NW_PERIOD)] && $::env(NW_PERIOD) ne ""} {
  if {[info exists ::env(NW_VECTOR_IO)]} {
    constrain_period $::env(NW_PERIOD)
  } else {
    create_clock -name core_clock -period $::env(NW_PERIOD) [get_ports clk]
  }
  set period [expr {$::env(NW_PERIOD) * $tu}]
  set_propagated_clock [all_clocks]
}
set drivers 0
foreach net [$block getNets] {
  if {[$net getSigType] in {POWER GROUND}} { continue }
  foreach terminal [$net getITerms] {
    if {[[$terminal getMTerm] getIoType] in {OUTPUT INOUT}} { incr drivers }
  }
  foreach terminal [$net getBTerms] {
    if {[$terminal getIoType] in {INPUT INOUT}} { incr drivers }
  }
}
set activity "vectorless (OpenSTA default input activity, propagated)"
if {[info exists ::env(NW_VCD)] && $::env(NW_VCD) ne ""} {
  read_vcd -scope $::env(NW_SCOPE) $::env(NW_VCD)
  set activity "vcd:$::env(NW_VCD)"
  # annotation coverage: run_activity.py rejects runs whose driver pins are not VCD-annotated
  report_activity_annotation -report_unannotated > $::env(NW_OUT).annot.txt
}
set p [sta::design_power [sta::cmd_scene]]
set groups {total sequential combinational clock macro pad}
set pj {}
for {set g 0} {$g < 6} {incr g} {
  set base [expr {$g * 4}]
  lappend pj "[jstr [lindex $groups $g]]: {\"internal_w\": [jnum [lindex $p $base]], \"switching_w\": [jnum [lindex $p [expr {$base+1}]]], \"leakage_w\": [jnum [lindex $p [expr {$base+2}]]], \"total_w\": [jnum [lindex $p [expr {$base+3}]]]}"
}

set fh [open $::env(NW_OUT) w]
puts $fh "{"
puts $fh "  \"design\": [jstr [$block getName]],"
puts $fh "  \"openroad_version\": [jstr [ord::openroad_version]],"
puts $fh "  \"stage\": [jstr $stage], \"parasitics\": [jstr $parasitics],"
puts $fh "  \"sdc_period_ns\": [jnum $sdc_period],"
puts $fh "  \"wns_ns\": [jnum $wns], \"tns_ns\": [jnum $tns], \"worst_hold_slack_ns\": [jnum $whs],"
puts $fh "  \"achieved_period_ns\": [jnum $achieved],"
puts $fh "  \"core_um\": {\"width\": [jnum [expr {double([$core dx]) / $dbu}]], \"height\": [jnum [expr {double([$core dy]) / $dbu}]]},"
puts $fh "  \"signal_drivers\": $drivers,"
puts $fh "  \"area_um2\": {\"die\": [jnum $die_area], \"core\": [jnum $core_area], \"std_cells\": [jnum $a_logic], \"macro_footprint\": [jnum $a_macro], \"sequential\": [jnum $a_seq], \"clock_tree\": [jnum $a_clk], \"buffers_inverters_non_clock\": [jnum $a_buf], \"physical_only\": [jnum $a_phys]},"
puts $fh "  \"cells\": {\"std_cells\": $n_logic, \"macros\": $n_macro, \"sequential\": $n_seq, \"clock_tree\": $n_clk, \"buffers_inverters_non_clock\": $n_buf, \"physical_only\": $n_phys},"
if {$certified ne ""} {
  puts $fh "  \"certified_period_ps\": $certified,"
  puts $fh "  \"certified_setup_slack_ns\": [jnum $cert_setup], \"certified_hold_slack_ns\": [jnum $cert_hold],"
}
puts $fh "  \"power_period_ns\": [jnum $period],"
puts $fh "  \"activity\": [jstr $activity],"
puts $fh "  \"power\": {[join $pj {, }]}"
puts $fh "}"
close $fh
puts "wrote $::env(NW_OUT)"
