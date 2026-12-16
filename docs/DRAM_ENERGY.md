# DRAM energy

Fabric tiers and explicit `noblewoods.rates/1` tiers with declared pin
organization derive installed organization and command service from the
selected protocol and population. Energy is available when the design
supplies evidence for the corresponding circuits. Use the existing `asserted`
mapping in the hardware definition. Add `memory.<tier>.dram_circuit` with the
tier name as its scope, a source that identifies the circuit evidence, and a
`value` mapping with the fields below. A rated tier with authored energy can
continue to use its declared boundary. For a rated instance composed of
parallel devices, supply the rank energy at that boundary in `rates`. The
circuit declaration on rated hardware requires one command-addressed device
per rated instance. Catalog ranks with a declared component population use
that organization to count participating devices directly.
An explicit rates tier takes the array assertion alongside its pin organization.
For DQ, supply measured channel capacitance under `channel_per_rise` or
directly declare sourced link energy at the device-side attachment. The rated
route must identify the attachment on both the data and request paths. A
generic link derivation leaves the device DQ energy open. An assertion of
`links.<attachment>.energy_pj_per_bit` on a derived attachment supplies a
device-side coefficient at its sourced conditions. The evaluator charges it
per physical DQ bit, independently of workload activity and Miller overrides.
Supply directional `dq` circuit inputs to model switching at different
activities. On-die tiers have
no external DQ term. Native bursts supply the completion model's transfer
granule at the device interface. A host path requires its own granule and
service evidence.

The expert study retains its ideal interface service ceiling. Its energy
uses the same circuit declaration and installed organization as other tiers.
The ceiling is a service counterfactual even when circuit energy is available.

| Field | Physical scope |
| --- | --- |
| `rails_v` | Positive supply voltages in V. Reference modes use the [JEDEC operating rails](../noblewoods/presets/memory/dram_rails.yaml). Supply the installed rails for devices that require a voltage selection, including bonded arrays. |
| `act_pre` | One opened and precharged page per component, including `cell_per_bit`, `bitline_per_bit`, `wordline_per_page` and `peripheral_per_page`. The page comprises the selected component's share of the logical channel row. |
| `read`, `write` | An already open row's column access, with `data_per_dq_bit` and `peripheral_per_burst`. The latter applies once per responding component. |
| `refresh` | A mapping from refresh mode to its circuit. Each mode gives the same load fields as a row cycle, `rows_per_bank` touched by one command, and `peripheral_per_command`. Per-bank mode also gives `banks_per_command`, which must meet the configured bank interval. For HBM the charge and target counts are expressed per modeled pseudochannel, with shared control apportioned from the physical command. |
| `standby` | Refresh-free installed-instance standby. Give `reference_c` and `samples` with `temperature_c` and `current_ma` on every supply. For a parallel device group, give the installed group current. |
| `dq` | Both `read` and `write` at the first attachment. Each gives `channel_per_rise`, `endpoint_per_bit`, the fraction of physical DQ bits that rise in `rise_fraction`, and `termination`. Give the selected termination's `rail`, `resistance_ohm`, `drop_v` and `conducting_fraction`. A circuit with inactive termination uses `disabled`. |

A load has `rail`, `capacitance_ff` and `charge_swing_v`. A list represents
distinct contributions on the same or different rails. Charge swing is the
integrated charging excursion for the stated event on that supply. Include
cell data and bitline precharge states in its derivation. For every load the
supply delivers energy `Vrail × (C × ΔV + Qadditional)`, with fF, V, and fC
giving fJ. `additional_charge_fc` can include independently characterized
transient conduction above the standby baseline. In a refresh circuit this
uses the refresh waveform and data restoration conditions. Use disjoint
loads or apportioned current measurements to avoid charging the same supply
current twice.

The column term counts physical burst bits. The row term counts ACT/PRE
cycles using the same address and page geometry as the memory service. A
refresh command charges the activated rows in its target banks and its
per-command control. Average power divides total refresh energy across
pseudochannels by the command interval. A controller with a faster specified
per-bank cadence charges that cadence. Solved temperature bands can change the
refresh cadence, the mode and associated occupancy. Standby uses the sum of
rail voltage times current and interpolates between adjacent characterized
temperatures within the measured interval. The thermal iteration reprices
refresh and standby and retains an unresolved result outside the measured
standby interval.

The DQ term uses the characterized terminal load, rise fraction and voltage
swing. An attachment with routed channel capacitance can use `route_per_rise`
in place of `channel_per_rise`. Give the charging rail, `charge_swing_v`, and
the coupling factor `miller` for the stated transition pattern. This uses the
installed route's ground capacitance plus the factored inter-net coupling at
the actual DQ swing. The termination current follows Ohm's law and is integrated over its
conducting fraction of the bit period. Endpoint loads include measured or
extracted transmitter and receiver activity for that direction. This price
replaces the first attachment's endpoint and channel estimate together. The
controller and subsequent links keep their own boundaries. Use the chosen
standard's termination mode, signaling level and device timing in the
source for the circuit definition.

Installed capacitances, hidden refresh row multiplicity, standby current and
physical channel termination are device and implementation properties. The
included timing profiles and rail values leave energy unresolved wherever
those properties lack evidence. Console and JSON report the missing paths.
