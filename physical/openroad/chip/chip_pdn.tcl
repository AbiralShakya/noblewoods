# The macro supply uses the M6/M7 ring and M7 straps over the die.
set_voltage_domain -name {CORE} -power {VDD} -ground {VSS}
define_pdn_grid -name {grid} -voltage_domains {CORE}
add_pdn_ring -grid {grid} -layers {metal7 metal6} -widths {1.40 2.0} -spacings {1.40 2.0} -core_offsets 2
add_pdn_stripe -grid {grid} -layer {metal7} -width {1.40} -pitch {30.0} -offset {2} -extend_to_core_ring
add_pdn_connect -grid {grid} -layers {metal6 metal7}
define_pdn_grid -name {blocks} -voltage_domains {CORE} -macro -default -halo {2.0 2.0 2.0 2.0}
add_pdn_connect -grid {blocks} -layers {metal6 metal7}
