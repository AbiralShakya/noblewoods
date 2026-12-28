# openroad -exit export_def.tcl   env DB, OUT: the routed database as DEF, and each master's size in um
read_db $::env(DB); set b [ord::get_db_block]; set u [$b getDbUnitsPerMicron].0
write_def $::env(OUT).def
set f [open $::env(OUT).masters w]; foreach i [$b getInsts] { set m [$i getMaster]; set s([$m getName]) "[expr [$m getWidth]/$u]\t[expr [$m getHeight]/$u]\t[$m isBlock]" }
foreach m [lsort [array names s]] { puts $f "$m\t$s($m)" }; close $f
