# Chip assembly above characterized blocks

`noblewoods.chip_model` estimates routing, clock distribution and the supply network from a placed design. `physical/openroad/chip` assembles the die with hard-macro abstracts and produces a reference for these estimates. The block models supply their own area, clock and energy.

The HBM example is `examples/design/hbm_floorplan_decode.yaml`. It requires qualified characterizations for the specified compute meshes. `data/chip/hbm_floorplan_inspect.json.gz` is a historical fixture for reproducing the geometry and analytical examples with provisional bank characterization. The fixture gives 28 blocks and eight loaded compute banks. A fresh inspection and its prediction accompany qualification of the example.

## Nangate45 routing and supply stack

- The global router uses metal2–metal10. The platform withholds 50% of the tracks on metal2–3 and 25% on metal4–10. The abstracts obstruct metal1–metal5 over the blocks.
- The power grid uses a metal6/metal7 perimeter ring and horizontal metal7 straps. The straps are 1.4 µm wide with 30 µm per-net pitch. Via6 connects them to the metal6 macro terminals, which use 2 µm strips at 40 µm per-net pitch. The assembly models the upper-metal macro supply. The floorplan cuts the placement rows around the macros and omits standard-cell tap and endcap insertion. CTS cell power is outside the fixed-macro IR solve.
- The die and requested core bounds lie on the 0.005 µm manufacturing grid. The gap between the die and core leaves room for the perimeter ring. All macros translate together by the ring clearance plus one placement-row height and one manufacturing-grid step. This accounts for inward site snapping by the floorplanner. Macro locations are applied in integer database units and checked for enclosure and overlap before the flow’s fixed-placement check. The isolated OpenROAD die includes this clearance. Its area and dimensions are reported separately from the nominal floorplan and package.
- The VDD bump array uses the power-delivery derivation’s microbump lattice in `data/derivations/pdn.json`. The reference uses 25 µm square contacts at 150 µm pitch with interval 1. The sensitivity arms use 15 µm contacts at that pitch and 25 µm contacts at 300 µm pitch.

## Global wires

The generator connects each route’s named placed endpoints. It emits one net for each installed conductor across all route planes. A shared-direction bundle uses one bidirectional conductor per lane. Separate bundles install conductors in each direction. Routes between coincident SRAM and compute ports install zero conductors. A macro can therefore retain its area and supply terminals without any signal pins.

The model sums conductor length along the floorplan paths, including waypoints. Its RUDY diagnostic distributes the demand from each path segment over a rectangular region following Spindler and Johannes (DATE 2007). Track availability is computed from layer pitches, router adjustments, power shapes and the union of macro footprints. The model omits clock demand, vias and access demand from RUDY. The OpenROAD result reports CUGR edge overflow and sums raw planar global-route segments between the packed macro pins. The model and router therefore have different congestion statistics and path constraints.

## Clock tree

The analytical clock is the same buffered tree that prices each tile's clock (`noblewoods.clock_htree`, see [the clock tree page](../backends/CLOCK_TREE.md)), built the way the reference CTS builds it. A trunk runs from the clock entry to the centre of the bank pins' bounding region. An H-tree then halves the region along its longer side at every level, with each branch point at the centre of its half, until one bank is left; the leaf arm runs from the last branch point to the bank's north-edge clock pin. Each bank pin is far from the others, so each pin is its own leaf group. A bank pin away from its half's centre gets a longer leaf arm, and that asymmetry is the model's skew. Wires are on the metal5 clock RC of the platform's `setRC.tcl` (1.5 Ω/µm, 0.109 fF/µm). `CLKBUF_X3` sites sit at branch points, arm starts and the cell's least-delay repeater pitch. A bottom-up pass chooses the sites that minimise the latest arrival with every stage within the library's load and transition limits, and each stage's load includes every branch it drives. Stages are timed from the cell's Liberty rise and fall delay and transition tables ([data/openroad/nangate45_clkbuf_x3.json](../../data/openroad/nangate45_clkbuf_x3.json)) plus the wire's distributed Elmore delay, with the slew carried to the next stage. Energy per cycle is the switched wire, pin and buffer-input capacitance at Vdd² plus the Liberty internal energy of each buffer; leakage and repeater area are the Liberty cell values. The I/O placer chooses the clock entry, so the floorplan-only prediction starts at the die centre, and the comparison evaluates the model at the applied entry and pins.

OpenROAD builds CTS on the clock input port and the north-edge bank pin locations. Each bank pin presents 1.421 fF based on the Nangate45 `CLKBUF_X3` input. Clock-cell power includes the inserted cells and the nets they drive. Coverage excludes the port-driven contribution. The record includes the clock source and sink geometry, per-net parasitic capacitance reports and each bank’s rising clock arrival. The comparison reports insertion delay and skew and includes a geometry-only recalculation of the analytical tree at the applied endpoints. The macro Liberty view supports clock load and power. Setup, hold and design frequency require internal timing arcs.

## Static VDD over the compute banks

The evaluator reports the worst loaded bank from a periodic VDD pad cell. The one-net sheet resistances are \(r_x = R_{\square,7} P_7 / w_7\) and \(r_y = R_{\square,6} P_6 / w_6\). The periodic solver spreads fixed bank power over its area and contacts the sheet along the strap chord under each pad. The VDD loss is reported beside the block ledger. Step energy, schedules and thermal calculations have their own accounting. The modeled loads use the busiest matrix format and idle power plus leakage for the other bank logic. SRAM, PHY, CTS, ground-return, package and transient effects require separate analysis.

PDNSim connects the centre of each macro power-pin rectangle to a common instance node through a 1 mΩ virtual edge. A single full-height rectangle per strip forces current toward its midpoint. Uniform current injection along a strip of length \(L\), resistance per unit length \(r\), and current \(I\) gives \(\Delta V = r I L/8\). The default flow subdivides each strip at the metal7 strap pitch, with the final piece shortened as needed. Every cut lies on the manufacturing grid.

The explicit periodic meshes illustrate how idealized pad and strap phase and tied terminals affect the static drop. Their extrema describe the sampled meshes. The finite-die OpenROAD comparison uses the uniform periodic estimate and includes the effects of the different current application, realized source nodes and perimeter geometry. The same-load segmented and single-rectangle OpenROAD arms isolate the macro-pin representation effect.

![Figure G](../figures/fig_g_chip_ir.png)

*Analytical strip and periodic-mesh calculations for the historical HBM geometry. The shaded region shows the spread of sampled idealized meshes.*

## Run and compare

Apply [openroad-gcell.patch](../../physical/openroad/chip/openroad-gcell.patch) to the pinned OpenROAD source at `93e80ffb10`, use the pinned ORFS platform, and set `NW_CHIP_OPENROAD` if the rebuilt executable is outside `PATH`. The target tile uses the shorter die axis divided by 256, rounded upward to the manufacturing grid. The platform’s native tile acts as the minimum. The flow captures the applied OpenDB grid and verifies it before accepting the record.

For a paired solver evaluation, also apply [openroad-grounded-psm.patch](../../physical/openroad/chip/openroad-grounded-psm.patch) and pass `NW_CHIP_PSM_DIRICHLET=1` to the patched executable. PDNSim fixes the same source-node voltages and factors the free-node conductance matrix with Eigen’s sparse Cholesky solver. The solve keeps explicit source resistances, the extracted connectivity, and the current assigned to each load. The case log records the matrix and factor sizes, ordering and solve times, and Kirchhoff current residuals. Use the same executable with the setting unset to obtain the stock sparse LU control.

```bash
noblewoods design examples/design/hbm_floorplan_decode.yaml --inspect --json-out inspect.json
python -m noblewoods.derivations.chip_grid --inspect inspect.json --output prediction.json
physical/openroad/chip/run_chip.sh inspect.json work record
NW_CHIP_PDN_ONLY=1 physical/openroad/chip/run_chip.sh inspect.json work-single record-single --power-pin-segment-um 0
python physical/openroad/chip/compare_chip.py record --unsegmented-record record-single \
  --inspect inspect.json --prediction prediction.json --json-out comparison.json
```

Use fresh work and record directories for each arm. `step-times.tsv` gives wrapper wall time and status. `openroad-step-times.tsv` records per-process wall time, CPU time, peak RSS and exit status. The comparison checks the completion manifests and raw files, placement, net connectivity and coverage, each applied bump pattern and connected bank load, and every bank clock arrival before computing signed model-minus-OpenROAD errors.

Pass `--pdn-only` to the comparison when running just the two fixed-macro power solves. In this mode both arms can run with the pinned stock executable, and the comparison reports the VDD results.

## Whole-die record

[record/chip.json](../../record/chip.json) is the `--record-out` summary for the HBM floorplan reference die: the full flow with 600 um power-pin segments, the unsegmented arm, IR-only ladder runs at 300 and 150 um, and the archived 30 um reference solve as the anchor. Signed errors are model minus OpenROAD over OpenROAD.

| Quantity | Model | OpenROAD (measured) | Error |
|---|---|---|---|
| Rising clock skew | 0.342 ns | 0.410 ns | −16.6% |
| Rising clock insertion delay | 5.699 ns | 5.429 ns | +5.0% |
| Clock tree power | 3.70 mW | 9.84 mW | −62.4% |
| Clock tree wire | 75.76 mm | 77.04 mm | −1.7% |
| Global route wirelength | 79,840 mm | 79,961 mm | −0.15% |
| Congestion | 0 RUDY tiles over capacity | 0 wire overflow, 12.1 via overflow | — |
| Worst VDD drop, reference bumps | 1.988 mV | 2.034 mV ± 0.50 mV | −2.3% |
| Average VDD drop, reference bumps | no model value | 0.852 mV ± 0.13 mV | — |

The IR drop is the first-order extrapolation in segment length to the 30 um target. The ± bound is the spread between the estimates from the (150, 300) and (300, 600) um pairs. Against the archived 30 um solve, the extrapolated worst drop is 0.045 mV higher and the average 0.31 mV higher. The 0.6x pad and 2x spacing cases are in the record without an anchor. The clock rows use the model at the applied clock entry and bank pins; their stated tolerance is 10% on insertion delay, 25% on skew and 5% on clock wire. The model times lumped stage loads, so it reads high on insertion delay. It does not include the placer's buffer displacement around macros or the long-wire repair buffers, so it reads low on skew. A per-region tiled solve with boundary conditions from a coarse global solve was not run tonight.

Run `python -m noblewoods.derivations.chip_grid` to regenerate the historical examples in [CHIP_ASSEMBLY_NUMBERS.md](CHIP_ASSEMBLY_NUMBERS.md).
