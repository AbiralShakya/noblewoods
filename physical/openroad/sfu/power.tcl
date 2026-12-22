# Power of the routed SFU from a gate-level VCD (typical corner, extracted parasitics).
read_db $::env(OUT)/routed.odb
read_liberty $::env(LIB)
read_sdc sfu.sdc
set_propagated_clock [all_clocks]
read_spef $::env(OUT)/routed.spef
read_vcd -scope tb_sfu/dut/u $::env(VCD)
report_power -digits 6
