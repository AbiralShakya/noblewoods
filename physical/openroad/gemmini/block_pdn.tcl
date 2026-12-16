# Power grid of a mesh block: the platform's metal1 rails and metal4 straps, plus metal5 and
# metal6 straps. The vertical metal6 straps are the block's power pins, which the top level's
# horizontal metal7 straps cross and connect to.
set_voltage_domain -name {CORE} -power {VDD} -ground {VSS}
define_pdn_grid -name {grid} -voltage_domains {CORE} -pins {metal6}
add_pdn_stripe -grid {grid} -layer {metal1} -width {0.17} -pitch {2.4} -offset {0} -followpins
add_pdn_stripe -grid {grid} -layer {metal4} -width {0.48} -pitch {56.0} -offset {2}
add_pdn_stripe -grid {grid} -layer {metal5} -width {0.93} -pitch {40.0} -offset {2}
add_pdn_stripe -grid {grid} -layer {metal6} -width {0.93} -pitch {40.0} -offset {2}
add_pdn_connect -grid {grid} -layers {metal1 metal4}
add_pdn_connect -grid {grid} -layers {metal4 metal5}
add_pdn_connect -grid {grid} -layers {metal5 metal6}
