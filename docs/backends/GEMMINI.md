# Gemmini weight-stationary meshes

The hypothetical Nangate45 fabric uses Berkeley Gemmini's weight-stationary Mesh beside each FPnew bank. Each PE holds two stationary weights and issues one native MAC per active cycle. INT8 multiplies signed operands and accumulates in wrapping INT32. BF16 uses a fused multiply-add with one rounding to FP32. The evaluator prices cross-fold addition on the adjacent vector bank and tracks the accumulator traffic in its matrix placement. [Pinned Mesh](https://raw.githubusercontent.com/ucb-bar/gemmini/8c3f9923a44a2fe2c7930587be297d6d4f8c09ca/src/main/scala/gemmini/Mesh.scala) · [Gemmini license](../../physical/openroad/gemmini/LICENSE.gemmini)

Use `logic.formats` for the installed matrix formats and `logic.matrix_rows` for a qualified row count. An INT8 mesh is square and a BF16 mesh uses half as many columns for equal weight-port width. Reference profiles request 64×64 INT8 and 64×32 BF16, or 16×16 and 16×8 on the wafer profile. A design requires matching qualified geometry. The vector-bank example explicitly selects the routed 16-row family. The catalogue lists qualified combinations of `logic.matrix_tile_rows`, `logic.matrix_tile_columns`, `logic.matrix_tile_latency`, `logic.matrix_output_delay` and `logic.mac_pipeline_stages`. Inspection shows the selected geometry, weight-register intake, core area, idle energy and operand-dependent energy.

The lowest ceiling among the installed Gemmini INT8, Gemmini BF16 and FPnew blocks sets the shared operating point. A tie reports each binding unit. The console and JSON name the binding ceiling for the selected configuration. The matched characterization comparisons use `clock_domains: {mode: shared}`. When a configuration declares separate domains, the installed timing ledger uses its declared grouping and charges accumulator handoffs through the existing domain model.

Controller delivery derived from the shared clock scales with compute under board and thermal throttling. Device memory and external links retain their independent service rates.

The mesh accepts one stationary weight row per cycle. The scheduling contract serializes each fold's load, stream and drain. Fill and drain follow the registered tile hops and MAC latency for the active format. The area boundary includes the mesh's resident weights, inter-PE registers, control propagation and clock tree. Local SRAM, off-mesh controllers, input skew and output deskew logic are outside the routed mesh. The area and power estimates depend on the selected size, pipeline and formats, the measured idle activity and the operand distribution.

## MAC pipelining

Set `logic.mac_pipeline_stages` to 0 to select the unmodified Gemmini BF16 PE. Its HardFloat `MulAddRecFN` executes the whole FMA in one combinational path. Gemmini's `tile_latency` registers separate tiles and cannot shorten that path. Settings 1 and 2 use Rocket Chip's `MulAddRecFNPipe`, with one register after the internal multiply-add and an optional second before final rounding. Both retain Gemmini's BF16 operands, FP32 partial sums and single nearest-even rounding per MAC. The archived split-pipelined comparison circuit rounded its FP32 multiply and add separately. Its rounding and timing trade-off is reported in the matched comparison below. INT8 always uses the stock PE. [Pinned Rocket Chip FMA, line 633](https://raw.githubusercontent.com/chipsalliance/rocket-chip/ece7b9ad544b07df39cd13b6fd7236562a26355d/src/main/scala/tile/FPU.scala) · [Source notices](../../physical/openroad/gemmini/)

Two BF16 significands produce at most 16 significand bits, so a normal-range BF16 product can fit exactly in FP32. At the ends of the FP32 exponent range, a split implementation can round an underflowing or overflowing product before the add. Both fused implementations carry the internal product into the add and round the combined result. The Rocket registers preserve that arithmetic contract.

For the Rocket variant the horizontal activation hop remains tile latency plus one. Vertical partial sums, weight propagation, valid, ID and last use the additional MAC stages. The input stimulus and the evaluator use those distinct delays. The preflight compares the stock and pipelined outputs at their respective retirement cycles on the same real and random operand words, including bubbles and tagged results. The routed-netlist run repeats the check. Stage zero elaborates unpatched Gemmini. The pipelined runner requires byte-identical stage-zero netlists after lowering each elaboration with sv2v for synthesis. The receipt retains both original SystemVerilog hashes, which can differ when Chisel source-location comments move. The arithmetic replay uses the same lowered stock netlist. An omitted output delay selects a characterized delay for the geometry. An explicit delay selects only matching evidence.

## Characterization

Chipyard 1.15.0 is pinned at `157dd69e49b9866be2bf8db390ee78bc38cd4438`, Gemmini at `8c3f9923a44a2fe2c7930587be297d6d4f8c09ca`, and Rocket Chip at `ece7b9ad544b07df39cd13b6fd7236562a26355d`. Chipyard's `build.sbt` builds both meshes with its `generators/hardfloat` dependency at `0ecaef097ce2accbd16a61613699450ed5533f29`. [Chipyard build definitions](https://raw.githubusercontent.com/ucb-bar/chipyard/157dd69e49b9866be2bf8db390ee78bc38cd4438/build.sbt) · [HardFloat license](../../physical/openroad/gemmini/LICENSE.hardfloat)

The stock elaborator accepts physical row and column counts, tile dimensions, tile latency and output delay. Both elaborators select weight-stationary dataflow, two matrix identifiers and serial accumulation within a tile. The Rocket variant uses single-PE tiles. The shared ORFS flow lowers the design with sv2v, targets 50% core utilization, inserts CTS and completes detailed route. Setup and hold are rechecked with OpenRCX SPEF and I/O delays of 20% of the certified period. [Stock elaboration](../../physical/openroad/gemmini/CharacterizeMesh.scala) · [Rocket elaboration](../../physical/openroad/gemmini/CharacterizeRocketMesh.scala)

The gate harness streams rectangular tiles from captured TinyStories 15M query and feed-forward down projections and from uniform random operands. Each record identifies its model site or seed and the exact tile stimulus. Activations and weights are quantized per token and per output channel for INT8. BF16 uses nearest-even conversion. The scoreboard checks every retired output in the RTL and routed-netlist runs against integer or exact rational arithmetic. The INT8 random input draws from all signed codes. The BF16 equivalence runs cover the finite operands in the recorded streams. Stationary compute, idle, weight shifts, and concurrent compute and shifts have separate zero-delay VCD windows. Incremental MAC and shift energies subtract the clocked idle measurement. Leakage and idle switching are charged once over elapsed time.

## Routed configurations

| Mesh | PEs per tile | Tile latency | Output delay | MAC stages | Core mm² | Ceiling GHz | pJ/MAC above idle | Idle pJ/cycle | Leakage mW | Ideal GMAC/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| INT8 8×8 | 1×1 | 0 | 0 | 0 | 0.14669 | 0.4421 | 1.1143 | 52.29 | 1.500 | 28.294 |
| BF16 8×4 | 1×1 | 0 | 0 | 0 | 0.47480 | 0.1755 | 9.4235 | 45.47 | 5.672 | 5.616 |
| BF16 8×4 | 1×1 | 0 | 0 | 1 | 0.69645 | 0.2532 | 9.0241 | 94.60 | 7.003 | 8.101 |
| BF16 8×4 | 1×1 | 0 | 0 | 2 | 0.65558 | 0.3255 | 7.7947 | 118.73 | 6.220 | 10.417 |
| INT8 16×16 | 1×1 | 0 | 0 | 0 | 0.60711 | 0.3984 | 1.1561 | 214.58 | 6.013 | 101.992 |
| INT8 16×16 | 1×1 | 1 | 0 | 0 | 0.76930 | 0.3915 | 1.2414 | 372.29 | 7.463 | 100.235 |
| INT8 16×16 | 1×2 | 0 | 0 | 0 | 0.60060 | 0.3448 | 1.1279 | 205.84 | 5.848 | 88.276 |
| INT8 16×16 | 2×1 | 0 | 0 | 0 | 0.51035 | 0.2917 | 1.0117 | 146.43 | 4.997 | 74.679 |
| INT8 16×16 | 2×2 | 0 | 0 | 0 | 0.53430 | 0.2806 | 1.0737 | 133.20 | 5.203 | 71.829 |
| BF16 16×8 | 1×1 | 0 | 0 | 0 | 2.66226 | 0.1518 | 10.0583 | 186.56 | 27.236 | 19.429 |
| BF16 16×8 | 1×1 | 0 | 0 | 1 | 2.64417 | 0.2400 | 8.5323 | 382.28 | 25.737 | 30.725 |
| BF16 16×8 | 1×1 | 0 | 0 | 2 | 2.66641 | 0.2957 | 8.1305 | 485.99 | 25.374 | 37.847 |
| INT8 32×32 | 1×1 | 0 | 0 | 0 | 2.46451 | 0.3574 | 1.1500 | 882.41 | 24.361 | 365.976 |

Ideal throughput assumes every PE retires a MAC each cycle at its mesh ceiling. The scheduler uses the shared clock and includes weight loading and wavefront fill and drain. The two-row INT8 tiles reduce area, MAC energy and fill and drain at the expense of clock ceiling. The extra inter-tile register increases area, MAC energy and fill and drain for the corresponding single-PE configuration. [Raw timing, leakage, activity and equivalence](../../data/openroad/nangate45_gemmini_characterization.json)

At full occupancy, total dynamic energy per MAC is active energy above idle plus idle energy per cycle divided by the number of PEs. At zero, one and two MAC stages this gives 10.84, 11.98 and 11.50 pJ/MAC for the BF16 8×4 mesh and 11.52, 11.52 and 11.93 pJ/MAC for BF16 16×8. At lower occupancy the idle contribution per useful MAC rises. Workload energy also includes leakage over elapsed time and weight shifts.

### Eight-row workload sensitivity

Each result holds the eight-row mesh, paired INT8 and BF16 formats, four-lane FPnew bank with two dividers, workload and memory fixed. The resulting shared clocks are 0.1755, 0.2532 and 0.3255 GHz at zero, one and two stages. Gemmini BF16 binds each clock.

| Workload | Tokens/s at 0 / 1 / 2 stages | Tokens/J at 0 / 1 / 2 stages |
| --- | ---: | ---: |
| HBM decode | 7.95 / 11.18 / 14.03 | 0.133 / 0.184 / 0.228 |
| LPDDR prefill | 97.76 / 139.96 / 178.71 | 9.38 / 12.18 / 14.39 |
| Causal attention | 636,224 / 876,770 / 1,079,366 | 43,054 / 58,503 / 71,182 |
| Speculative serving | 1.30 / 1.86 / 2.37 | 0.0397 / 0.0559 / 0.0703 |

Two stages are the eight-row BF16 default. They give the highest throughput and tokens/J on all four workloads. Relative to one stage, the two-stage mesh occupies less core area, uses less above-idle energy per MAC and adds eight fill/drain cycles. Relative to stock, it uses more area and clocked idle energy. Larger geometries have their own clock and overhead measurements.

The 16×8 BF16 wafer mesh also defaults to two stages. Its clock ceiling rises from 0.1518 GHz in stock form to 0.2400 GHz at one stage and 0.2957 GHz at two stages. All three configurations have about 2.66 mm² of core area. The second stage increases ideal throughput by 23% over one stage at a 3.5% increase in full-occupancy dynamic energy per MAC. The longer wavefront and higher clock energy matter on short or lightly occupied work. The stock 16×16 INT8 mesh is unchanged.

### Sixteen-row workload sensitivity

Each run installs 16×16 INT8 and 16×8 BF16 meshes, plus four FPnew lanes and two dividers per bank. BF16 sets the shared ceiling at all three stage counts. The wafer run uses the reference geometry and placement. The other runs select this geometry for a matched comparison at their declared workloads and memory capacity.

| Workload | Tokens/s at 0 / 1 / 2 stages | Tokens/J at 0 / 1 / 2 stages |
| --- | ---: | ---: |
| HBM decode | 12.86 / 19.85 / 23.91 | 0.194 / 0.285 / 0.332 |
| LPDDR prefill | 189.14 / 296.29 / 362.68 | 14.06 / 17.84 / 19.09 |
| Causal attention | 533,504 / 829,698 / 1,006,385 | 32,604 / 48,651 / 57,214 |
| Speculative serving | 2.216 / 3.470 / 4.238 | 0.0614 / 0.0921 / 0.1089 |
| Wafer decode | 29.24 / 44.73 / 53.52 | 0.01570 / 0.01788 / 0.01785 |

On the wafer, two stages improve throughput by 83% and efficiency by 14% relative to stock. They improve throughput by 20% relative to one stage, with 0.15% lower tokens/J. The wafer's array count, memory capacity and reticle layout are identical across these runs.

## Blocks and assembled meshes

Place and route runs once per block design, as characterization. The evaluator never waits on it. A block is a rectangle of Gemmini's single-PE tiles with Mesh's registered hops. Its routed results ship in [the block library](../../data/openroad/nangate45_gemmini_blocks.json): core size, cell area, detailed-route signoff, the port-constrained and internal clock limits, boundary timing and pin capacitance from its abstract timing model, measured energy per MAC, idle, weight shift and leakage, and the toggle rates of the words that cross between blocks. A mesh that no flat record covers is assembled from the largest library block that tiles it. The console and JSON name the block used and identify the mesh ceiling as analytical.

The routed INT8 8×8 macro has 0.15625 mm² core area, 0.0787113 mm² cell area, a 2,254 ps certified port-constrained period and zero detailed-route violations. The captured-operand run measures 1.13631764859375 pJ per MAC above idle and 53.79866359 pJ per idle cycle. The macro can tile single-PE INT8 meshes with zero tile and output delay whose dimensions are multiples of eight. The catalogue prefers exact flat entries where available. The block record binds the routed views, capture, activity, timing and paired pin locations by SHA-256.

The routed 8×8 BF16 macro with two MAC pipeline stages has 1.33491 mm² core area, 0.650821 mm² cell area, a 3,138 ps certified port-constrained period and zero detailed-route violations. The captured-operand run measures 7.94928715 pJ per MAC above idle and 232.1358144 pJ per idle cycle. The two-stage macro supplies compatible single-PE BF16 meshes with zero tile delay and dimensions that are multiples of eight. The separate stock lookup requires evidence at MAC pipeline depth zero.

The mesh places equal LEF footprints on a snapped grid with a nominal 15 µm routing channel and a 40 µm placement margin on each edge. Its core includes the margin. Cell area sums the macro contents and estimated top-level registers and clock buffers. A boundary setup bound includes the block launch time at the estimated wire and pin load, the Elmore wire delay, the receiving setup time and the nominal clock-arrival spread. Control, valid, IDs and last flags participate in the clock bound. The block's routed port-constrained period remains a bound for the assembled top. The timing ledger identifies characterized load coverage and records hold and slew estimates where the abstract supplies the relevant arcs. Full extracted STA supplies physical signoff.

The metal7 clock tree follows each branch to the macro clock inputs using their characterized capacitance. It reports maximum insertion delay and nominal leaf spread. Wire energy is half C·V² per transition. Activation and weight transitions replay the block's characterized operand streams. Partial-sum transition estimates extend the streams to deeper rows. The estimates use zero initial sums and reuse one internal block power measurement for each row. Power depends on these operand, load and routing assumptions. The model includes clock charge for MAC pipeline edge registers. Additional edge data switching, control switching under sparse or reloading workloads, and IR drop require physical evidence. [Assembly model](../../noblewoods/backends/mesh_assembly.py) · [Block generator](../../physical/openroad/gemmini/CharacterizeMeshBlock.scala)

The installed evaluator uses the packaged block records. These are composed predictions from those blocks. The macro-routed comparisons below cover INT8 through 64×64 and BF16 through 32×32. The BF16 64×64 row is an analytical estimate. The hierarchical BF16 64×64 implementations described below are separate implementations; by default the evaluator takes that geometry's energies, clock cap and estimated area from the folded implementation's record, as described under Use in the evaluator.

| Format | Mesh | Core mm² | Cell mm² | Period ps | pJ/MAC | Idle pJ/cycle | Leakage mW |
|---|---|---|---|---|---|---|---|
| INT8 | 16×16 | 0.795 | 0.315 | 2,254 | 1.145 | 215.8 | 6.22 |
| INT8 | 32×32 | 2.950 | 1.259 | 2,254 | 1.149 | 864.3 | 24.87 |
| INT8 | 64×64 | 11.355 | 5.038 | 2,254 | 1.150 | 3,459.5 | 99.52 |
| BF16 | 16×16 | 5.817 | 2.616 | 3,138 | 7.978 | 930.6 | 51.68 |
| BF16 | 32×32 | 22.639 | 10.440 | 3,138 | 7.991 | 3,719.4 | 206.78 |
| BF16 | 64×64 | 89.312 | 41.707 | 3,138 | 7.997 | 14,871.0 | 827.19 |

Composition takes milliseconds at every size. The block characterization is a one-time cost. In seconds, the INT8 8×8 block took synth 44, floorplan 9, place 64, CTS 22, global route 44, detailed route 154, finish 40 and gate-level activity 793. The BF16 two-stage block took 100, 92, 728, 158, 403, 1,681, 401 and 3,676. Detailed route and gate-level activity dominate. Flat references grow with the cell count, which is 4×, 16× and 64× the block at 16×16, 32×32 and 64×64. Flat 64×64 runs therefore do not fit a two-hour job, so the macro-routed top is the reference that remains practical at that size.

Gemmini has no input-stationary dataflow. The input-stationary target is the weight-stationary mesh holding a tile of token activations while the weight rows of successive output channels stream through it. `measure_mesh.py --stationary activations` measures that use on the same routed circuit. `CharacterizeMesh` also elaborates Gemmini's output-stationary and dual-dataflow meshes. Their gate harness drives the weight-stationary mode.

## Macro-routed meshes

Each block routes on metal1 to metal6 (`MAX_ROUTING_LAYER`, set with `override` because the platform configuration assigns its own limit after the design configuration) and its abstract obstructs only those layers. That leaves metal7 and metal8 free over the blocks for the top power grid, which lands on the blocks' metal6 power pins. The abstract stage and the top configuration both reject a block that obstructs a layer above its limit. `compare_macro_route.py` compares the composed mesh with the macro-routed top. Records are in `data/openroad/nangate45_gemmini_macro_route.json`.

Each block's abstract `.lib` carries the routed clock tree's insertion delay as `min_clock_tree_path` and `max_clock_tree_path` arcs on its clock pin (INT8 8×8 0.260 / 0.296 ns, BF16 8×8 0.523 / 0.636 ns), and its clock-to-output and setup/hold arcs include that tree. The abstract stage rejects a model without the arcs. The top's port delays (20% of the period) are referenced with `-reference_pin` to the clock pin of the block or top-level register each port connects to, as a neighbouring register on the same clock branch would launch or capture it (`top_io.tcl`). Period certification reads those references back from the routed SDC. Hold is repaired after global routing with a 20 ps margin (`HOLD_SLACK_MARGIN`) on estimated parasitics. After detailed routing, `post_route_hold.tcl` runs as the ORFS `POST_DETAIL_ROUTE_TCL` step, before filler insertion. It extracts the routed layout with OpenRCX, repairs hold at margin 0 on those parasitics, legalizes the buffers and routes them in the same router session, and repeats on each new extraction until hold is met. The extracted clock wire skew to the top-level MAC-pipeline shift registers is about 0.23 ns at BF16. At 16×16 the extracted worst hold slack goes from −117.5 ps to −0.8 ps after the first pass and to +0.2 ps after the second.

Routed active power covers the whole design at the routed period. It is the routed top-level cells over the top's captured-operand windows, plus each placed macro's routed gate-level power over the block's real-stimulus windows, with its switching rescaled from the block period to the routed period. The macro term comes from the same block record as the composed model, so the power column tests the top-level cells and the period, not the per-instance macro switching.

| Mesh | Core area mm² (composed / routed) | Period ps (composed / routed certified) | Active power W at the routed period (composed / routed) | Routed setup / hold slack ps |
|---|---|---|---|---|
| INT8 16×16 | 0.79485 / 0.79468 (+0.02%) | 2,254 / 2,294 (−1.7%) | 0.2280 / 0.2277 (+0.16%) | +1.4 / +139.1 |
| INT8 32×32 | 2.95017 / 2.94984 (+0.01%) | 2,254 / 2,296 (−1.8%) | 0.9135 / 0.9095 (+0.44%) | +1.3 / +93.5 |
| INT8 64×64 | 11.35505 / 11.35440 (+0.01%) | 2,254 / 2,296 (−1.8%) | 3.6584 / 3.6376 (+0.57%) | +1.1 / +16.8 |
| BF16 16×16 | 5.81651 / 5.81606 (+0.01%) | 3,138 / 3,258 (−3.7%) | 0.9642 / 0.9848 (−2.1%) | +1.5 / +0.2 |
| BF16 32×32 | 22.63861 / 22.63770 (+0.00%) | 3,138 / 3,340 (−6.0%) | 3.7702 / 3.8202 (−1.3%) | +0.8 / +0.3 |

Relative errors are (composed − routed) / routed. The INT8 rows are in `data/openroad/nangate45_gemmini_macro_route.json`, with SHA-256 digests of each top's `timing.json` and `top-activity.json` and the block's `activity.json` and `MeshBlock.lib`. Of the INT8 top-level power, 0.5, 1.7 and 6.3 mW is in the top-level cells. BF16 records are in `data/openroad/nangate45_gemmini_macro_route_bf16.json`. Of the BF16 16×16 and 32×32 routed power, 25.1 and 70.5 mW is in the top-level cells. At 32×32 the post-route repair takes extracted hold from −149.2 ps to −9.4 ps and then +0.3 ps in two passes. BF16 64×64 is characterized separately as a hierarchical test structure, below. From 16×16 to 32×32 the top's global routing grows from 7 to 147 s and its post-global-route repair from 30 to 383 s. Both grow about quadratically in cell count, which projects to more than an hour for each at 64×64.

`collect_signoff_top.py` collects a top signed off hierarchically outside the OpenROAD flow into the same row form. A manifest records, for each signoff job, the exact files it read and wrote with their SHA-256 digests. Every report given to the collector must match its manifest entry. The stream-out must have written the layout from the same implementation database the timing ran on, and DRC and LVS must have read that layout. LVS must have read the recorded source netlists, and each child view must match its pinned digest. The mode constraints, view clock latency, floorplan and every Liberty file the timing analysis loaded must come from that database. Coverage and finite-drive reports must come from jobs that copied this timing run.

Rows, columns, MAC pipeline depth, tile latency and input ports come from the elaborated PE and mesh Verilog. The period comes from the one clock on the clock port in the routed constraints. The hierarchy is the list of cells that hierarchical LVS compared, which must run from the elaborated PE through the module that holds the tiles to the elaborated top. A row is written only if all of the following hold:

- Setup and hold cover the same distinct boundary scopes, with the same endpoint counts as an earlier analysis of the same interface, and finite, non-negative slack. The reset scope is counted as part of the external inputs.
- Every dynamic seam endpoint is covered, and the constant seam nets match their listing.
- The late and early coverage reports agree on any check type both list. Tested sequential checks equal the endpoints of the register, macro and seam scopes, and tested external-delay checks equal the endpoints of the output scopes. No check is violated, and every untested check is listed by check type and pin with its reason.
- Every executed DRC rule on the top cell, including at least one antenna rule, reports zero results.
- Every hierarchy level compares CORRECT against the source cell of the same name.

The input bits the constraints leave without a driver must be listed exactly, clock ports included. The row states a physical input closure only from a finite-drive re-timing whose commands, apart from input drivers, are exactly the routed mode constraints and the analysis view clock latency, each in its own order. The drivers must name exact ports or all inputs, use a library cell or a positive drive resistance, and drive every listed data and reset input on rising and falling transitions for both minimum and maximum analysis. The re-timing must pass on the external input, input-to-register and reset scopes with the same endpoints. Clock ports keep an ideal source at the start of the propagated clock tree. Otherwise the row says the inputs are timed with ideal sources. The row records the finite driver and the input arrival times. It also records every other source the same job re-timed, each marked as passing or not; only the recorded driver closes the inputs.

The routed period is the constrained period, not a minimum-period search. A die larger than one reticle field of the fabric catalog is refused unless it is declared a circuit characterization test structure. Such a row characterizes the circuit only. It is not a manufacturable single die and claims no stitching.

Power comes only from a captured-operand activity record at the constrained period. It names exactly the timing Liberty files and the checked layout, and lists every other file it read. Any of those that is also a recorded signoff file, such as the top parasitics or the LVS source netlist, must carry the recorded digest, and the top parasitics must be among them. Every window must have checked outputs, no mismatches and finite power. The total, which includes the top input-port nets charged from their extracted capacitance, must equal the core power plus those nets. The row keeps both figures and lists what the model leaves out. It sets the core figure, area and period beside the composed model's as descriptive values, each with the reason they differ, and reports no error between them. It reports whole-design power only when every net is annotated from the replay and the input ports are driven, and otherwise reports partial power and names what is missing.

### Hierarchical BF16 64×64 test structure

A BF16 64×64 mesh with two MAC pipeline stages and tile latency 0 was implemented hierarchically. The hierarchy runs from the PE through `MeshBlock`, `MeshGroup16x8`, `Mesh2Groups` and `Mesh4Groups` to `Mesh`. Each of the top three levels places two identical copies of the level below. The record, the last row of `data/openroad/nangate45_gemmini_macro_route_bf16.json`, was collected with `collect_signoff_top.py`.

It is a circuit characterization test structure, not a product die. The routed die is a 109.31 × 2.07 mm strip, longer than one 26.08 × 32.60 mm reticle field, and no stitching is validated. Presets keep the reticle limit, and no preset uses this floorplan.

| Quantity | Value |
| --- | --- |
| Core area | 226.09 mm² (109.31 × 2.07 mm core) |
| Clock | 3,600 ps constrained period, typical corner, one analysis view |
| Worst setup / hold slack | +22 ps / +19 ps across every boundary scope and the sibling seam |
| Timing checks | 15,874 setup and 15,874 hold checks met, none violated. 4,096 of each are untested, all on nets tied to logic 0: 1,024 seam outputs, 1,024 child outputs into top-level registers and 2,048 zero-extended inputs. |
| Input drive | The 3,713 data and reset input bits arrive 720 ps after the clock edge and are timed with ideal sources in the signoff analysis. Re-timed with a BUF_X32 driving cell on every transition and analysis, the paths launched from those inputs have worst setup +24 ps and worst hold +321 ps. The design's overall worst slack stays +22 ps setup and +19 ps hold. A weaker BUF_X8 driver fails the reset setup check by 61 ps, so the required drive strength is part of the result. The record lists every source the re-timing ran, passing or not: BUF_X32 and INV_X32 drivers pass; BUF_X8, a flip-flop output and input transitions of 0.199 ns or slower do not. No other driver or buffer tree is claimed. The clock port keeps an ideal source at the root of its propagated tree. |
| Physical verification | Calibre DRC: 167 rules, 11 of them antenna rules, 0 results. Calibre LVS: all six levels compare correct. |
| Power | 15.50 W for the whole mesh at the 3,600 ps period, from post-layout gate-level simulation of a full-occupancy stationary window on captured operands. All 24,480,727 nets are annotated from the replay. 0.23 mW of that charges the top input-port nets; the core alone is 15.50 W. That is about 13.6 pJ per PE per cycle. Zero-delay activity leaves glitch power out, and there is no IR drop, one typical corner, and the external drivers' own power is outside the mesh. |

The composed prediction from the 8×8 library block is 89.31 mm² of core at a 3,138 ps minimum period and 14.06 W at the 3,600 ps period. The record keeps both figures as descriptive values, each with its reason, and reports no error between them. The composed figure assumes a compact grid with the block's own routing channels; the routed core is a single row of groups, with each level's boundary rim and seam. The routed period is the constrained period, not a minimum-period search.

### Folded BF16 64×64 implementation

The same hierarchy was also implemented with its four `Mesh2Groups` pair blocks folded under a routed top level into a 29.59 × 7.85 mm die, which fits one reticle field. The pair blocks enter the top-level timing as their characterized timing models and are signed off at the pair level. This is the BF16 64×64 record the evaluator applies.

| Quantity | Value |
| --- | --- |
| Die and core | 232.362 mm² die (29.59 × 7.85 mm), 232.151 mm² core. The four pair blocks take 199.057 mm² (85.7%). |
| Placed logic cells | 31.237 mm²: 7.765 mm² per pair block (6,314 µm² per PE) and 0.177 mm² of top-level logic. Logic-cell utilization is 15.6% inside each pair block and 36% inside each PE. |
| Clock | 3,640 ps supported period, typical corner, +4 ps setup and +12 ps hold. The 3,600 ps target fails setup by 36 ps on the reset input and five output paths. Measured periods run from 3,600 to 4,200 ps. |
| Electrical | No maximum-capacitance, maximum-transition or signal-integrity glitch violations at any measured period. |
| Physical verification | Calibre DRC: 0 results, antenna rules included. Calibre LVS: correct at all five levels. The final netlist is structurally equivalent to the unfolded one. The router's own process-antenna check lists 362 entries on 190 driven nets that Calibre passes; the cell libraries in that check carry no output diffusion area, which accounts for the difference, but the entries were not re-checked independently. |
| Power | 15.52 W in the compute window at 3,640 ps: 6.77 W internal, 8.08 W switching and 0.67 W leakage. 9.809 pJ per MAC above idle, against 9.639 pJ for the strip at 3,600 ps (+1.8%). The pair and folded top are 1.2–2.7% of dynamic energy; the PE, row and group levels come from the strip's measurement, whose toggle counts this netlist reproduces exactly. |

The die is 232 mm² because the pair blocks carry floorplan slack, not because the mesh needs it. The record's area is therefore an estimate: the 31.237 mm² of placed logic cells at an assumed 70% placement utilization, 31.237 / 0.70 = 44.624 mm². The implemented die is reported beside it as a fact. The clock and the wire energy were measured on the implemented die, whose wires are longer than a 70%-utilization placement of the same cells would need. They are therefore conservative relative to the estimated area: area and clock or energy do not describe one layout.

#### Use in the evaluator

`logic.matrix_columns` sets each format's physical mesh columns, for example `{bf16: 64}` with `logic.matrix_rows: 64`. By default INT8 is square and BF16 has half the columns. A geometry that no record or library block covers is refused.

A record in `data/openroad/nangate45_gemmini_characterized_energy.json` applies only to a composed mesh whose platform, format, rows, columns, tile size, tile latency, output delay and MAC stages all match it. Every record, whatever the design, has the same fields: its geometry, the floorplan it was implemented on (a name, a description and whether it is compact, meaning its placement matches the evaluator's composed compact grid), its post-layout simulated windows, its signoff period and slack, optionally the input and output delay it was constrained with and the shorter period at which it did not close, optionally a measured core area with its source and scope, and the record's source, scope and limitations. When a geometry has more than one record, the one on a compact floorplan applies. A geometry may have at most one compact record, and a geometry without one may have only one record. The energy and area choices affect only that mesh. A clock cap can slow every installed format and the vector unit because they share one clock.

- `logic.matrix_energy` is `characterized` by default. The energy per MAC and per weight write above idle, the idle energy per cycle, the leakage and their internal shares come from the record's post-layout simulated stationary, idle, shift and mixed windows, in place of the composed values. `composed` keeps the block composition.
- `logic.matrix_clock` is `auto` by default. The composed compact-floorplan clock estimate, which is not signed off, is capped at the period the matching implementation was signed off at on its own floorplan. `composed` keeps the compact estimate.
- `logic.matrix_area` is `characterized` by default. A record on a compact floorplan that carries a core area, measured or estimated from its measured cells, replaces the composed area with it. A record on any other floorplan never supplies area, because its core does not describe the evaluator's mesh. `composed` keeps the block composition.

BF16 64×64 has two records. The single-row strip test structure is not compact and never supplies area. The folded implementation is compact, so it applies: its energies, its 3,640 ps signed-off clock cap and its estimated 44.624 mm² area. Its area is an estimate, so inspection reports it as estimated from the measured cells and gives the implemented die beside it. The three choices are independent. Inspection and JSON report the record, its floorplan, the clock cap and the composed values replaced, under `characterized_energy`, `characterized_area` and `reference_clock` of each mesh.

The windows are post-layout gate-level simulation estimates, not silicon measurements:

- Idle is the clocked mesh with every PE fed valid zero-valued tokens.
- Leakage is the idle window's state-weighted leakage.
- The PE, row and group levels are summed over their own instances; the pair blocks and the folded top are computed on their own extracted parasitics.
- Each window is a 36-cycle capture at one captured-operand site.
- Core power leaves out the top input-port nets (2.89 mW at 3,640 ps) and the external drivers.
- The clock and the wire energy come from the implemented die at 15.6% logic-cell utilization, so they are conservative relative to the estimated 44.624 mm² area.

The mixed window adds to within 0.04 pJ per cycle of the compute and shift windows.

| BF16 64×64 | Composed | Post-layout simulated |
| --- | --- | --- |
| MAC above idle | 7.997 pJ | 9.809 pJ |
| Weight write above idle | 0.320 pJ | 1.212 pJ |
| Idle | 14,871 pJ/cycle | 13,887 pJ/cycle |
| Leakage | 827 mW | 677 mW |

| BF16 64×64 clock | Value |
| --- | --- |
| Composed compact estimate, not signed off | 318.7 MHz (3,138 ps) |
| Signed-off period of the matching implementation | 274.7 MHz (3,640 ps); the 3,600 ps target does not close |

| BF16 64×64 area | Value |
| --- | --- |
| Composed from the library block | 89.31 mm² |
| Estimated from the folded implementation's logic cells (default) | 44.624 mm² |
| Implemented folded die | 232.362 mm² |

[`examples/design/bf16_mesh64.yaml`](../../examples/design/bf16_mesh64.yaml) runs Llama-3.2-1B prefill at 512 tokens on four chips with tensor parallelism 4, each chip with four banks. The table shows it with each energy, clock and area choice. Prompt tokens/s and tokens/J are for the whole system. Power is per chip, so tokens/J is prompt tokens/s divided by four times the per-chip power. Every energy and power term of these runs is covered, with no partial energy scope:

| `matrix_energy` / `matrix_clock` / `matrix_area` | Clock | Prompt tokens/s (system) | Tokens/J (system) | Power W per chip |
| --- | --- | ---: | ---: | ---: |
| characterized / auto / characterized (default) | 3,640 ps | 499.56 | 3.609 | 34.60 |
| characterized / auto / composed | 3,640 ps | 499.56 | 3.611 | 34.59 |
| composed / auto / characterized | 3,640 ps | 499.56 | 3.454 | 36.16 |
| composed / auto / composed | 3,640 ps | 499.56 | 3.456 | 36.13 |
| characterized / composed / characterized | 3,138 ps | 576.99 | 3.872 | 37.26 |
| characterized / composed / composed | 3,138 ps | 576.99 | 3.873 | 37.25 |
| composed / composed / characterized | 3,138 ps | 576.99 | 3.703 | 38.95 |
| composed / composed / composed | 3,138 ps | 576.99 | 3.706 | 38.93 |

These runs use the HotSpot thermal solve. Where HotSpot is not installed, the thermal check reports unchecked and the default row reads 3.653 tokens/J instead of 3.609, at the same throughput.

At either clock, the energies alone leave throughput unchanged and raise tokens/J by 4.5%. No power or thermal limit binds this workload. Its matrix arrays are busy for under 1% of each step, so the lower idle energy and leakage outweigh the higher energy per MAC.

The clock cap alone lowers throughput by 13.4% and tokens/J by 6.8%. The matrix and vector units share one clock, and the step is dominated by vector reduction time.

The area choice leaves throughput unchanged and moves tokens/J by under 0.1%.

At 3,640 ps each 64-column BF16 array takes 35.2 GB/s of stationary weights, one row of 64 BF16 values per cycle, with 64 cycles to load a tile and 256 fill and drain cycles.

## Matched 4×4 comparison

| Format | Compute mesh | Core mm² | Cell mm² | Clock ceiling GHz | Dynamic pJ/MAC |
| --- | --- | ---: | ---: | ---: | ---: |
| INT8→INT32 | Reference comparison circuit | 0.03430 | 0.01798 | 0.668 | 1.887 |
| INT8→INT32 | Gemmini | 0.03441 | 0.01997 | 0.487 | 2.057 |
| BF16→FP32 | Reference pipelined multiply/add | 0.1530 | 0.07833 | 0.399 | 6.019 |
| BF16→FP32 | Gemmini | 0.2391 | 0.15674 | 0.183 | 12.216 |

These four matched random-operand streams include busy clock energy. Both Gemmini netlists matched 2,048 result words per format. Gemmini's fused BF16 PE completes the multiply and add in one path with one rounding. The comparison BF16 circuit splits the product and accumulator add across pipeline stages and rounds each to FP32. The fused datapath, inter-tile registers and data conversion contribute to Gemmini's 2.03× dynamic energy and 0.46× clock in this comparison. That ratio describes this mesh size, activity and timing constraint. [Matched data](../../data/openroad/nangate45_gemmini_comparison.json)

## Published cross-check

The ISSCC 2014 Fig. 1.1.9 estimates give 0.2 pJ for an 8-bit integer multiply and 0.1 pJ for a 32-bit integer add at 0.9 V. The corresponding FP estimates are 1.1 pJ for a 16-bit float multiply and 0.9 pJ for a 32-bit float add. Using E ∝ V², the sums would be about 0.45 and 2.99 pJ at 1.10 V at the same capacitance and activity. The matched 4×4 INT8 and BF16 Gemmini points use about 4.6× and 4.1× those sums. They include inter-PE data and control switching, weight selection, FP operand recoding, accumulation and busy clock energy. The technology library, activity and circuit boundary differ from the published primitive-op estimates. [Horowitz, Fig. 1.1.9](https://pages.cs.wisc.edu/~markhill/restricted/isscc2014_horowitz_power_scaling.pdf#page=5)

Zhang et al. report a BF16-to-INT8 area ratio of 2.53 for sixteen MACs synthesized in the Nangate45 library. The routed 4×4 Gemmini meshes have a cell-area ratio of 7.85, about 3.1× the published ratio. The latter compares complete meshes with resident weight registers, inter-PE data and control registers, and CTS. Gemmini also widens both BF16 operands to the accumulator format before a general FP32 fused datapath. The observed ratio includes these implementation and boundary differences together. [Zhang et al., § VII and Table IV](https://www.eecs.harvard.edu/~htk/publication/2022-hpca-zhang-mcdanel-kung.pdf#page=11) · [Gemmini arithmetic](https://raw.githubusercontent.com/ucb-bar/gemmini/8c3f9923a44a2fe2c7930587be297d6d4f8c09ca/src/main/scala/gemmini/Arithmetic.scala#L321)
