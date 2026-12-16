# Analyze the same routed circuit, parasitics, constraints, and activity at each corner.
read_liberty $::env(THERMAL_LIBERTY)
read_verilog $::env(THERMAL_NETLIST)
link_design $::env(THERMAL_TOP)
set leaf_cells [list]
foreach inst [get_cells -hierarchical *] {
    if {[$inst is_leaf]} {
        lappend leaf_cells $inst
        puts "THERMAL_MODEL [get_property $inst ref_name]"
    }
}
foreach inst [concat [list [sta::top_instance]] $leaf_cells] {
    set pins [$inst pin_iterator]
    while {[$pins has_next]} {
        set pin [$pins next]
        if {![$pin is_driver] || [$pin is_pwr_gnd]} { continue }
        set connected [$pin connected_pin_iterator]
        while {[$connected has_next]} {
            set load [$connected next]
            if {[$load is_load]} {
                puts "THERMAL_DRIVER [get_property $pin full_name]"
                break
            }
        }
        $connected finish
    }
    $pins finish
}
read_sdc $::env(THERMAL_SDC)
read_spef $::env(THERMAL_SPEF)
set clocks [all_clocks]
if {[llength $clocks] != 1 || [llength [all_registers -level_sensitive]]} {
    error "thermal timing requires one clock and edge-triggered registers"
}
set clk [lindex $clocks 0]
set clock_name [get_name $clk]
set rise [llength [all_registers -rise_clock $clock_name -edge_triggered]]
set fall [llength [all_registers -fall_clock $clock_name -edge_triggered]]
if {($rise && $fall) || $rise + $fall != [llength [all_registers -edge_triggered]] || $rise + $fall == 0} {
    error "thermal timing requires registers clocked on the same edge"
}
set_propagated_clock $clocks
read_vcd -scope $::env(THERMAL_VCD_SCOPE) $::env(THERMAL_VCD)
puts "THERMAL_ACTIVITY_BEGIN"
report_activity_annotation -report_unannotated
puts "THERMAL_ACTIVITY_END"
puts "THERMAL_PARASITICS_BEGIN"
report_parasitic_annotation -report_unannotated
puts "THERMAL_PARASITICS_END"
check_setup -no_clock -unconstrained_endpoints
report_worst_slack -min -digits 10
# OpenSTA returns SI seconds. Include paths through IO delay constraints.
puts "THERMAL_CLOCK $clock_name [sta::find_clk_min_period $clk 1]"
puts "THERMAL_POWER_BEGIN"
report_power -digits 10
puts "THERMAL_POWER_END"
