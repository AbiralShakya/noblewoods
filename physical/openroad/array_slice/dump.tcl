# Instances and nets of a database as text for measure.py. env: N, DB
set OUT /w/out/$::env(N); read_db $OUT/$::env(DB).odb; set b [ord::get_db_block]; set u [$b getDbUnitsPerMicron].0
set f [open $OUT/$::env(DB).tsv w]; set c [$b getCoreArea]; puts $f "C\t[expr ([$c xMax]-[$c xMin])/$u]\t[expr ([$c yMax]-[$c yMin])/$u]"
foreach i [$b getInsts] { set m [$i getMaster]; puts $f "I\t[$i getName]\t[$m getName]\t[expr [$m getWidth]/$u*[$m getHeight]/$u]\t[$m isBlock]" }
foreach n [$b getNets] {
  if {[$n getSigType] == "POWER" || [$n getSigType] == "GROUND"} { continue }; 
  set d ""; set s {}; foreach t [$n getITerms] { set i [[$t getInst] getName]; if {[$t isOutputSignal 0]} { set d $i } else { lappend s $i } }
  puts $f "N\t[$n getName]\t[$n getSigType]\t0\t$d\t[join $s "\t"]"
}
close $f
report_wire_length -net * -detailed_route -file $OUT/$::env(DB).len
