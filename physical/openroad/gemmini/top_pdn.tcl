# Power grid of an assembled mesh: the platform's metal1 rails, metal4 and metal7 straps for the
# top-level cells, with the metal7 straps crossing every block and connecting to its metal6 pins.
set_voltage_domain -name {CORE} -power {VDD} -ground {VSS}
define_pdn_grid -name {grid} -voltage_domains {CORE}
add_pdn_stripe -grid {grid} -layer {metal1} -width {0.17} -pitch {2.4} -offset {0} -followpins
add_pdn_stripe -grid {grid} -layer {metal4} -width {0.48} -pitch {56.0} -offset {2}
add_pdn_stripe -grid {grid} -layer {metal7} -width {1.40} -pitch {30.0} -offset {2}
add_pdn_connect -grid {grid} -layers {metal1 metal4}
add_pdn_connect -grid {grid} -layers {metal4 metal7}
define_pdn_grid -name {blocks} -voltage_domains {CORE} -macro -cells {MeshBlock} \
  -orient {R0} -halo {2.0 2.0 2.0 2.0}
add_pdn_connect -grid {blocks} -layers {metal6 metal7}
