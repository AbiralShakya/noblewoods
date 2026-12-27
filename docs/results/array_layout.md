# Does the tall array still win once its feeding is laid out?

26 December 2026, in progress. RTL, scripts and how to run them: [array_slice](../../physical/openroad/array_slice/README.md). Predictions, written first: [array_layout.md](../predictions/array_layout.md). Everything here is a layout of a slice in open tools and its simulation; no chip exists.

## Where it stands

| | A: 64 rows, 1 sum access | C: 64 rows, 2 accesses | B: 128 rows, 16 loaded a clock, 2 accesses |
|---|---|---|---|
| Columns | 8 | 8 | 4 |
| Floorplan | one stack, block 130 um wider | facing macros, block 130 um wider | one stack |
| Repair margin | 30% | 20% | none |
| Detailed routing | 0 violations | 0 violations | not reached, congested in global routing |
| Period, slow library, extracted wires | **6.32 ns** | **6.29 ns** | 6.21 before routing |
| Period, typical, set by the SRAM macro's own cycle | 1.95 ns | 1.95 ns | |
| Clean at slow and typical | **yes** | **no**: 14 loads and 5 slews over | |

What is left of the 1.149 is **not known**: B has not been routed. The first periods below, from before the repair, are kept for the record.

**Correction, 26 December: the routed slice A is not electrically clean, and its 6.32 ns is not final.** At the slow library 225 pins are over the cells' own limits for load or slew (135 at typical), the worst at 2.5 times its load limit, on buffers the placer added and on cells of the mesh. Delays there are read past the end of the library's tables.
Our reports listed them and this page did not. It has been repaired and routed again under the same rules as the others ([below](#a-through-the-common-flow)); every other period on this page from before that repair has the same fault. 53,655 outputs have no extracted wire: they are unused ones, such as a flip-flop's second output, on nets without a load.

- **A is set by its multiply-add**, not by feeding. The weight bus needs 3.19 ns of the slow clock, the climb of the sums into the cells 3.90, the SRAM read as half a clock 3.58.
- **C routes, globally, in two of five floorplans** (next section). Its ports cost wire and a floorplan that suits them, hardly any area.
- **B needed help.** The clock-tree tool hung 123 clock pins on buffers up to 3.7 mm away, which cost 1.6 ns of hold. Moved to the nearest leaf, it closes before routing. B also has clock gates of at most 32 flip-flops; A and C do not.

## C's floorplans

All 8 columns, 60% cells, the same netlist but for the multiplexers' module, asked for 6.2 ns at the slow library. Every macro takes 0.056 mm2 with its margins; C has eight and A four, and the chip already holds both.

| Floorplan | Core, um | Without the macros' ground, mm2 | Before routing, slow | Tracks over | Metal 4, 6 full | Wire, m |
|---|---|---:|---:|---|---|---:|
| A, one stack of 4 | 369 x 3,147 | 0.940 | 6.24 ns | 0 | 52, 50% | 7.50 |
| C, one stack of 8 | 370 x 3,758 | 0.943 | 6.26 | **316, fails** | 53, 55% | 8.60 |
| C, the same, multiplexers fixed at the macros' foot | 370 x 3,758 | 0.943 | 6.67 | still over after 24 of 50 passes, stopped | | |
| C, 60 um wider | 431 x 3,231 | 0.947 | 6.34 | still over after 6 of 50 passes, stopped: not known | | |
| **C, split**: a bank at each end of the mesh | 370 x 3,758 | 0.943 | 6.27 | 0, after 15 passes | 51, 59% | 8.58 |
| **C, 60 um wider and multiplexers at the foot** | 431 x 3,231 | 0.947 | **6.23** | 0 | 46, 48% | 7.80 |

- Wire is the global router's estimate.
- **The last one is routed in detail: 0 route violations, 0 hold violations, 6.34 ns at the slow library with extracted wires.** It has the same fault as A, 338 pins over their load or slew limit, so it is being repaired and routed again too. The split one was stopped in detailed routing.
- **What C costs beside its macros:** 0.004 to 0.008 mm2 a slice at equal cell use, so at most 0.06 mm2 for a 64x64 array of eight slices, under 1%. Eight slices count the activation triangle eight times over, for A and C alike.
- Fixing the multiplexers beside their macros keeps one climbing lane for each pair of columns and not two. Without the wider channel that was not enough.
- A was laid out in the narrow block only, so part of the drop in metal use of the last row is the shape and not C.

## A through the common flow

`flow_d.tcl` with `MARGIN=20`, 60% cells, 8 columns, the slow library asked for 6.2 ns, the same netlist: the flow D went through. Everything below is from extracted wires. A slice is clean with no violation of any kind at slow and typical. **Neither is.**

| | A, one stack | A, 130 um wider | A, my own repair, another flow |
|---|---:|---:|---:|
| Period, slow | **6.28 ns** | 6.30 | 6.29 |
| Period, typical: the SRAM macro's own cycle | 1.95 | 1.95 | 1.95 |
| The logic at typical | 1.84 | 1.86 | 1.84 |
| Route violations | 0 | 0 | 0 |
| Capacitance over: slow, typical, fast | 10, 10, 10 | 2, 2, 2 | 4, 5, 5 |
| Slew over: slow, typical, fast | 4, 0, 0 | 0, 0, 0 | 1, 0, 0 |
| Hold missed at slow, typical | 0, 0 | 0, 0 | 2, 0 |
| **Hold missed at fast**, worst | 48, 20 ps | 0 | 210, 17 ps |
| Cells and macros, um2 (788,081 before any repair) | 793,102 | 788,342 | 796,642 |
| Core, mm2 | 1.162 | 1.161 | 1.162 |
| Wire, m | 5.86 | **5.05** | 5.86 |
| Clock skew, slow | 1.08 ns | 0.76 | 0.80 |
| Wrong sums from the routed gates | 0 of 544 | 0 of 544 | not run |
| pJ a multiply-add, 16 vectors a tile, no glitches, all glitches | 2.50, 3.24 | 2.41, 3.10 | |
| The same, 2 vectors a tile | 4.20, 5.11 | 3.93, 4.78 | |
| pJ to load a weight | 1.97 | 1.67 | |

- **What is left over:** buffers of the two smallest sizes, added by the placer, each driving one or two loads through 380 to 800 um of wire. They are at most 11% over for load and 6% for slew. The router's estimate, with 20% to spare, was still short of the extracted wire.
- **The wider block has 14% less wire and takes 4 to 7% less energy at the same area and period.** Its four macros stand one across, as in the narrow block. So a design laid out only in the wide shape looks better than A by that much for no reason of its own.

### The second and last round: clean

`MARGIN=30`, hold margin as before at 5 ps, nothing else changed. **Both shapes are clean: no route, capacitance, slew or hold violation at slow and typical, from extracted wires.** The wide one is A's side of the final pair with D, chosen before its result.

| | A, 130 um wider | A, one stack |
|---|---:|---:|
| Period, slow, set by the multiply-add | **6.32 ns** | 6.33 |
| Period, typical, the SRAM macro's own cycle | 1.95 | 1.95 |
| The logic at typical | 1.87 | 1.84 |
| Route violations | 0 | 0 |
| Capacitance and slew over, slow, typical, fast | 0 | 0 |
| Hold missed at slow, typical | 0, 0 | 0, 0 |
| Hold missed at fast, worst | 2, 2 ps | 34, 27 ps |
| Cells and macros, um2 | 789,228 (+0.1%) | 794,401 (+0.8%) |
| Core, mm2 | 1.161 | 1.162 |
| Wire, m | 5.05 | 5.86 |
| Wrong sums from the routed gates | 0 of 544 | 0 of 544 |
| pJ a multiply-add, 16 vectors a tile, no glitches, all | 2.41, 3.11 | 2.51, 3.25 |
| The same, 2 vectors | 3.94, 4.79 | 4.22, 5.13 |
| The clock alone, pJ a clock | 178 | 188 |
| pJ to load a weight | 1.68 | 2.00 |

Against the run at 20 the period is 0.3 and 0.9% longer; against no repair the cells are up by under 1%. The first, unclean layout had 6.32 ns too, with delays read past the tables.

| Prediction | Found |
|---|---|
| R11, one stack: 1.5 to 3.5% more cells | 0.8%, **miss** |
| R12, R13: 6.2 to 6.4 ns; 0 to 3 loads, 20 to 80 holds at fast | 6.33; 0 and 34 |
| R14 to R17, wide: 6.2 to 6.35 ns; 0 or 1 load; 0 to 20 holds at fast; the rest within 1.5% of the run at 20 | 6.32; 0; 2; within 1.1% |

| Prediction | Found |
|---|---|
| R1, R2: 6.20 to 6.35 ns slow, 1.95 typical | yes |
| R3: 1 to 2.5% more cells | 0.6 and 0.0%, **miss** |
| R4: up to 10 loads and slews left | 14 at slow, **miss**; 2 in the wide one |
| R5: the wide block within 1.5% in period and 3% in wire | period yes; wire 14% less, **miss** |
| R7: 20 to 80 holds missed at fast | 48 |

## C through the common flow

Facing macros with the multiplexers between them, 130 um wider, `MARGIN=20`, beside A in the same width and at the same margin. C was not run at 30, where A became clean.

| `MARGIN=20`, 130 um wider | C | A |
|---|---:|---:|
| Period, slow; typical | 6.29; 1.95 ns | 6.30; 1.95 |
| The SRAM read alone, typical | 1.75 ns | 1.50 |
| Route violations | 0 | 0 |
| Capacitance over: slow, typical, fast | **14, 14, 14**, at most 12% | 2, 2, 2 |
| Slew over: slow, typical, fast | **5**, 0, 0, at most 6% | 0, 0, 0 |
| Hold missed: slow, typical, fast | 0, 0, 0 | 0, 0, 0 |
| Cells without macros, um2 | 601,091 (+0.9%) | 595,635 |
| Core without the macros' ground, mm2 | 0.938 | 0.938 |
| Wire, m | 5.71 (+13%) | 5.05 |
| pJ a multiply-add, 16 vectors a tile, no glitches, all | 2.11, 2.79 | 2.41, 3.10 |
| The same, 2 vectors | 4.06, 4.90 | 3.93, 4.78 |
| The clock alone, pJ a clock | 184 | 177 |
| Wrong sums from the routed gates | 0 of 800 | 0 of 544 |

- **The second sum port costs C no period and no core area here.** It costs 13% more wire, mostly the lanes and registers between macros and mesh, and four more macros in use, which the chip already has.
- At 16 vectors C fills every multiplier slot and A half, so C's lower energy is the same idle clock spread over twice the products. With both a quarter full C takes 3% more.
- With the macros in one stack the SRAM read set C's typical period, at 2.59 ns. Facing, it no longer does.
- The pins over their limits are smallest-size buffers with one or two loads behind about 370 to 500 um of wire, and one of the next size with 795.

| Prediction | Found |
|---|---|
| R6: 6.2 to 6.4 ns slow | 6.29 |
| R6: 2.3 to 2.7 ns typical, set by the SRAM read | 1.95, set by the macro's cycle, **miss** |
| C5: 10 to 20% less energy than A at full use | 12% |

## A, as first routed, before any repair

1.16 mm2 of core, 0.19 of it macros. 11.4 mm of wire a multiplier.

| Part | Cells, um2 | Wire, mm |
|---|---:|---:|
| Multiply-add cells, 512 | 486,759 | 3,340 |
| Activation skew, 16,640 bits | 80,741 | 266 |
| Loader: skew, repeaters | 23,335 | 219 |
| Loader: bus down the columns | | **1,188** |
| Sums: registers, multiplexers, lanes | 4,014 | 247 |
| Clock tree | 2,091 | 389 |

The loader is 4% of the cells and **24% of the wire**: 2.32 mm of bus past each multiplier. Clock skew is 0.38 ns typical and 0.83 slow. Four paths miss hold at the slow library, by 17 ps at worst; none at typical. The routed gates gave 544 correct sums of 544.

**Energy**, typical library, 25 C, from 32 clocks of the routed gates with Gaussian operands; 99.96% of pins annotated. Glitches with each cell type's mean delay, all of them counted, which SPICE does not support (it kept 42% in our INT8 cell).

| A | No glitches | With all glitches |
|---|---:|---:|
| 16 vectors a tile, half the slots used, pJ a multiply-add | 2.50 | 3.26 |
| 2 vectors a tile, a quarter used | 4.19 | 5.13 |
| The SRAM's accesses, on top | 0.13 | |
| Clock alone, array at rest, pJ a clock | 187 | |
| To load one weight, 8 columns | 1.96 pJ | |

With 16 vectors the activation skew takes 17% of the energy and the loader 3%. With 2 vectors the loader takes 21%.

## On the chip

The engine left out the activation skew. At the measured 4.85 um2 a bit and 60% use, with BF16 derived (twice the bits, three clocks a row):

| | Die used before | With feeding | Tokens/s, 16 users | mJ a token, before and with |
|---|---:|---:|---:|---:|
| Eight 64x64 | 821 mm2 | 829.0 | 305.6 | 186.8, 187.3 |
| Four 128x64 | 824 | **838.8 of 840** | 351.2 | 173.5, 174.4 |

The ratio stays 1.149, with B's period taken as equal to A's, which is not measured yet. B's triangle takes 15 mm2 and leaves 1.2. Any other cost of B, such as the wider channel, no longer fits. A clock 5% longer takes 4.6% of B's tokens/s.

Option: `accuracy: {array_feeding: laid_out}`, off by default; its B values are provisional until B is routed.

## Misses so far

| Predicted | Found |
|---|---|
| C7: without registers beside the macros the SRAM read sets A's period, 6.8 to 7.5 ns | it does not: 3.58 ns, with 2.6 to spare |
| C3, C4: C's lanes do not double and it routes | in the first floorplan they do, and it does not |
| C12: multiplexers at the foot are enough | not without a wider channel |
| Skew 0.15 to 0.25 ns typical | 0.38 |

## Traps we fell into

- A flow without timing-driven placement left C at 6.83 ns and A at 6.32 before routing. The gap was one badly sized cell. With it, 6.26 and 6.24.
- OpenSTA matched one pin in eight of a VCD whose names hold brackets, and guessed the rest without an error. Check the count it prints.
