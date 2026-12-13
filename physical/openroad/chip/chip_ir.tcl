# Solve at the fixed macro floorplan, with the same loads in each pin variant.
foreach lib $::env(NW_LIBS) { read_liberty $lib }
read_db $::env(NW_RESULTS)/2_floorplan.odb
read_sdc $::env(NW_RESULTS)/2_floorplan.sdc
source $::env(PLATFORM_DIR)/setRC.tcl
source [file join [file dirname [info script]] chip_database.tcl]
set_pdnsim_net_voltage -net VDD -voltage $::env(NW_VDD)
source $::env(NW_PSM_SOURCES)
foreach {name watts} $nw_bank_loads {
  set_pdnsim_inst_power -inst $name -power $watts
}
set_debug_level PSM solve 3
set_debug_level PSM timer 1
foreach case $nw_bump_cases {
  lassign $case tag dx dy size interval
  if {$tag ne $::env(NW_IR_CASE)} { continue }
  puts "NW_IR_CASE $tag bump_dx=$dx bump_dy=$dy bump_size=$size bump_interval=$interval"
  flush stdout
  chip_report_checkpoint $::env(NW_RESULTS)/2_floorplan.odb
  if {$tag eq "reference"} { write_chip_database $::env(NW_OUT).floorplan.tsv }
  set_pdnsim_source_settings -bump_dx $dx -bump_dy $dy -bump_size $size -bump_interval $interval
  analyze_power_grid -net VDD -source_type BUMPS -error_file $::env(NW_OUT).$tag.pdn.rpt \
    -voltage_file $::env(NW_OUT).$tag.voltage.csv
  puts "NW_IR_COMPLETE $tag"
}
