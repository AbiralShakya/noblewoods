# Process nodes

VLSR's default process is FreePDK45 with NanGate45 cells, fully characterized. Two other paths exist:

- **Predictive nodes for a chip spec** (`process: {node: 7|5|3}`): scale the characterized 45 nm chip, anchored on routed
  ASAP7 blocks at 7 nm.
- **ASAP7 as a fabric process** (`hardware.dies[].node: asap7`): run a design directly on the routed ASAP7 blocks.

A roadmap-based [quick look](#quick-look-wire-and-device-scaling) covers a single lane at 16, 14 and 10 nm. To replace
the process files with your own, see [process packs](TECHPACKS.md).

```bash
vlsr design --catalog --json-out process-catalog.json    # lists each node, its evidence and what is unavailable
vlsr design examples/process/registered_ddr5.yaml --offline --detail --json-out projection-result.json
```

| Node | Characterized or modeled components | Unavailable or assumed |
| --- | --- | --- |
| FreePDK45 | NanGate45 logic, FreePDK45 wire models and OpenRAM SRAM. | System-level assumptions follow the selected architecture. |
| ASAP7 (predictive kit) | Nominal RVT inverter, routed 4×4 INT8 and BF16 Gemmini meshes, one native BF16/FP32 FPnew lane, a 16-lane registered datapath, and M6 to M8 wire geometry. | Bank-level SRAM timing and power, qualified chip-to-chip endpoints, and fabrication cost and yield. |
| 7, 5, 3 nm chip specs | The 45 nm chip, scaled; 7 nm uses the ASAP7 blocks where they exist. | **Predictive.** 5 and 3 nm rest on published scaling factors alone. |
| 16, 14, 10 nm | Device and tight-pitch wire scaling for one unbuffered lane. | **Scaled, not characterized.** |

## Predictive nodes for chip specs: 7, 5 and 3 nm

A chip spec on a design base can set `process: {node: 45|7|5|3}`; `nangate45` and `45` are the characterized library.
Every result carries a `process` record with the factors, their bands and what stays unscaled. Specs at each node are in
the [chip catalog](../examples/chips/README.md).

| block | rule (node / 45 nm) |
| --- | --- |
| logic energy (MAC, FPnew operation, idle clock, weight write) | sqrt(CPP·P1) · V² |
| logic area | 45 → 7 nm cell-site area CPP·H; 7 → 5 → 3 nm the foundry's published density gains (1.84×, 1.6×) |
| leakage | simulated inverter leakage ratio (45 nm VTL to ASAP7 RVT); 5 and 3 nm held at 7 nm (not published) |
| SRAM macros | area as logic to 7 nm, then the published HD bit-cell ratios; energy sqrt(area)·V²; H-tree wires c·V² |
| die outline | the 45 nm outline × used area (node) / used area (45 nm), floored by the HBM shoreline: two 14.2 × 11 mm stacks need a 14.2 mm side, 201.6 mm² |
| clock | the 45 nm routed clock (`clock: {basis: iso_45}`); at 7 nm, `asap7_signoff` uses the routed ASAP7 periods, at 5 nm `asap5_estimate` 0.67 of them |
| HBM interface lanes and devices | unchanged |

**At 7 nm, measured ASAP7 ratios replace these rules** for the matrix arrays, vector lanes, on-die wires, hybrid bond,
SRAM macro area and bit-cell leakage. The rules remain for SRAM access energy, and blocks with no 7 nm version take the
mean ratio of the routed ones.

`vlsr.node_scaling.check_7nm()` applies the rules to each block that has a routed ASAP7 version and reports the error,
which sets each factor's band:

| quantity at 7 nm | rule against routed ASAP7 |
| --- | --- |
| energy per operation (MAC, FMA, add, multiply) | 10 to 38 % low |
| idle clock energy | 46 to 48 % low |
| logic area | 44 to 45 % low |
| leakage | 6 to 10× low |
| SRAM macro area | 2.1× high |
| bus and hybrid-bond energy | within 7 % |

**5 nm on ASAP5, when a chip file asks** (`examples/chips/nw5_vlsr_realistic.yaml`). ASAP5 is an open predictive kit with transistors, rules and four cells but no cell library, so this is an estimate and weaker than 7 nm:

```yaml
process: {node: 5}
clock: {basis: asap5_estimate}          # 0.67 of the ASAP7 sign-off periods: an assumption
accuracy: {use: corrected, node_chain: asap5, node_sram_energy: published, bus_cross_section: asap7_m9, bus_edge: stacks}
```

| What | From |
| --- | --- |
| logic area | the routed ASAP7 blocks × 0.366, our synthesis of the multiply-adds with four cells of each kit; the default step is 0.54 |
| clock | assumed. The same synthesis has 0.43 to 0.46 with no wires between cells; the foundry's published step is 0.87 |
| energy, leakage, SRAM | from 7 nm by the node table (`node_chain`) |
| wires at the die's edge | borrowed from ASAP7, 0.32 um pitch, under the memory stacks (`bus_edge: stacks`) |
| SRAM and controller periods | 45 nm's. At this clock the SRAM is the slower of the two: 3.84 ns against 3.54 |

`asap5_estimate` needs node 5 and `node_chain: asap5`. The other 5 nm files keep the rules above and the 45 nm clock. Evidence: [split_by_node.md](results/split_by_node.md).

**16 nm is for machines of parts only** (`vlsr.ideas.machine(node=16)`; a chip spec refuses it). It follows the same rules from a 90 nm gate pitch, 64 nm metal, a 576 nm cell, a 0.070 um2 bit cell
and 0.80 V. Beside the blocks of a 16 nm chip ([study](studies/architecture.md)): SRAM energy 1 and 14 % low, SRAM area 13 % low to 33 % high, an array cell twice the energy and area of
that chip's dot-product unit, a router 2.8 times too small. Leakage is held at the 7 nm value.

These errors do not affect 7 nm results where the ASAP7 ratio is used directly. They are the best available indication of
how far the 5 and 3 nm results may be off. Every input, with its source sentence and the values that are not published,
is in [node_table.yaml](../data/process_nodes/node_table.yaml).

## ASAP7 as a fabric process

`hardware.dies[].node` selects the owning die's logic and wiring. On-die SRAM follows its host die, and an explicit
`tiers[].node` on an on-die SRAM tier must agree with that die. External DRAM technology and its attachment are specified
separately. A cross-die route needs evidence for both endpoints. Public timing configurations select their on-die wire
technology through `hardware.tech`. Relative technology files resolve from the file that declares them, including
inherited configurations.

**The example.** `registered_ddr5.yaml` prices a 4×4 BF16 projection: on-die data transfer, register-window area, DDR5
device service and the separately modeled board attachment. Its `banked_45nm` profile names a fabric architecture; with
ASAP7 ownership it selects the routed 4×4 compute blocks and ASAP7 clocks and wires. The generated controller window pays
for outstanding transactions and command state, including powered clock and leakage. The attachment PHY timing is
reported as incomplete. Larger mappings can require local scratch SRAM.

**SRAM.** The 512×64 6T122 bank has a LEF outline and Liberty access arcs, and Xyce supplies held-cell leakage and
read-column evidence. Whole-bank timing and power would need decoder, wordline, arbitration, clock and delivery
characterization, so a request for a bank is refused. The refusal names the hardware field and the reason.

**Registered lane.** Characterized for 16 simultaneous on-die lanes with extracted parasitics at 0.70 V and 25 °C, over
129 clock slots at 500 ps. Held, alternating and pseudorandom data each deliver 2,048 useful bits and cross 0, 2,032 and
1,019 data transitions at both launch and capture. The held case gives the powered clock network; the switching increment
is the difference from it. Leakage is separate.

**Wires.** The model keeps ground and adjacent coupling terms and prices opposite-switch loading, via resistance and
registered endpoint delay. Routes charge each span, including pipelined boundaries. For one-track M7, with pitch, length,
endpoints, vias and switching held fixed:

| length | FasterCap, shielded geometry | OpenRCX R and C, bare LEF geometry | difference |
| --- | ---: | ---: | ---: |
| 10 µm | 16.640 ps | 15.925 ps | 0.715 ps |
| 100 µm | 187.142 ps | 172.640 ps | 14.502 ps |

Both fit their twice-first-moment delay budgets. The tighter M8 point failed the convergence tolerance, so M8 uses the
accepted two-track geometry.

## Circuit evidence and replay

Circuit values are nominal and scoped to the routed configuration.

- [Component evidence](../data/process_nodes/asap7.json): setup and hold, area, route legality, annotation and activity
  at the selected points.
- [Replay manifest](../data/process_nodes/asap7_replay.json): tool and dependency pins, image and artifact digests,
  simulation windows, routed trials and the FreePDK45 control.

**What the measurements did**

1. **Routing.** ORFS routed each block with matching RVT TT Liberty and PDK views, configured by
   `physical/openroad/flow/make_process_config.py`, and `physical/openroad/scripts/nw_analyze.tcl` analyzed the result.
   Setup and hold are compared at the same SDC boundary, with 20 % of the period budgeted on each I/O boundary.
2. **Lane activity.** Icarus ran the final netlist with `physical/openroad/sim/tb_parallel_link.v` for the three data
   patterns. OpenSTA power on each VCD is normalized by `physical/openroad/scripts/read_lane_activity.py`.
3. **Matrix and vector blocks.** Both process arms ran the same operand streams and retired the same work: 4×4 Gemmini
   meshes through `physical/openroad/gemmini/measure_mesh.py`, and one FPnew lane with one divider, three pipeline
   registers and native BF16. Idle dynamic energy, incremental active energy and leakage are charged separately. Operands
   came from a public TinyStories checkpoint, pinned in the manifest.
4. **Wires.** `physical/fastercap/geom/check_asap7_line.py` compared the FasterCap geometry
   (`physical/fastercap/geom/asap7_beol.py`) with OpenRCX extractions of three bare M7 wires at 0.064 µm pitch and 0.032 µm
   width, using 32 and 64 distributed sections.
5. **SRAM.** `physical/openroad/scripts/read_asap7_sram.py` reads the 6T122 views, and
   `physical/openroad/scripts/probe_asap7_sram_write.py` checks an estimated write driver. The read transient uses an
   adapted BSIM-CMG level 107 model and OpenFinRAM periphery, at the midpoint of a 0.02588 to 0.04527 fF bitline bracket
   per position.

**What a replay needs that this repository does not include.** A bit-exact replay is not possible from this repository
alone:

- the generators for the bare M7 extraction, the vector-lane activity bench, and helper modules that the operand capture
  and the SRAM write probe import;
- the exact revisions of the scripts whose digests differ from `local_file_sha256` in the manifest;
- the OpenFinRAM periphery source, which declares no root license at the pinned commit and must be obtained upstream.

Check any file you recover against the digests in the manifest before using it.

## Quick-look wire and device scaling

```bash
vlsr design examples/process/tight_pitch_14nm.yaml --quick-look --json-out quick-look.json
```

A `process_quick_look` mapping takes `node_nm`, `length_mm` and `lane_gbps`. The length must be positive and within the
modeled reticle diagonal. Quick look writes its own JSON and rejects evaluation and floorplan options.

- **Devices** are scaled from the nearest eligible characterized inverter, ASAP7 for 16, 14 and 10 nm, with the ratios of
  [Stillmaker and Baas](https://vcl.ece.ucdavis.edu/pubs/2017.02.VLSIintegration.TechScale/).
- **Wires** use the tight-pitch R, C and via resistance of the
  [2016 IRDS More Moore roadmap](https://irds.ieee.org/images/files/pdf/2016_MM.pdf#page=15).
- **The lane** uses the nearest eligible full-swing unbuffered driver and receiver, currently FreePDK45.

Each result reports the reciprocal of the endpoint delay plus the twice-first-moment wire delay, with ideal input steps
and opposite-switching neighbors. This is a conservative budget: a request above it falls outside the estimate, and the
true maximum rate remains unresolved. Wire energy is conditional on the modeled neighbor loading and equal rise and fall
counts. The console and JSON include separate sensitivities to endpoint delay, resistance and capacitance.
