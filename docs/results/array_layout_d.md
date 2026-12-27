# Does split D's array route, and what does it cost?

27 December 2026 (UTC). D is 64 rows with twice the sum ports and 16 weight rows loaded a clock ([fixed_area.md](fixed_area.md)); A has one port and loads 8 rows. Predictions, written first: [array_layout_d.md](../predictions/array_layout_d.md). RTL, floorplans and commands: [README_D.md](../../physical/openroad/array_slice/README_D.md).

**An 8-column INT8 slice routes and meets the period of A's slice, 6.3 ns, at the slow and typical libraries.** It misses hold on 22 paths at the fast one. Slices of 8 columns, INT8, NanGate45, laid out in open tools through one flow with one set of margins. Both D and A are clean at the slow and typical libraries: no route, load, slew or hold violation on extracted wires. No array of 64 columns was laid out.

## D against A

A in the same wide block is the fair pair, chosen before either result. The narrow A stands beside it, since the shape alone saves A 14% of its wire.

| | **D**, `flat8r30` | **A, wide**, `a_wide30` | D over A | A, narrow, `a_stacked30` |
|---|---:|---:|---:|---:|
| Period, slow | 6.28 ns | 6.32 | -0.5% | 6.33 |
| Period, typical | 1.96 ns | 1.95 | +0.2% | 1.95 |
| Standard cells, um2 | 654,482 | 596,521 | **+9.7%** | 601,383 |
| Core, mm2 | 1.449 | 1.161 | +24.9% | 1.162 |
| Core without the macros' ground, mm2 | 1.003 | 0.938 | **+7.0%** | 0.939 |
| Wire, m | 6.44 | 5.05 | **+27%** | 5.86 |
| of it the lanes of the sums | 0.24 | 0.23 | +6% | 0.25 |
| 16 vectors a tile, pJ a multiply-add: no glitches, all | 2.28, 3.03 | 2.41, 3.11 | **-5%, -3%** | 2.51, 3.25 |
| 2 vectors a tile: no glitches, all | 4.66, 5.60 | 3.94, 4.79 | **+18%, +17%** | 4.22, 5.13 |
| Clock alone, array at rest, pJ a clock | 242 | 178 | +36% | 188 |
| Hold missed at the fast library, worst | 22, 26 ps | 2, 2 ps | | 34, 27 ps |

**What D does not cost**

- **Period.** D is 32 ps shorter, which is within the scatter: D's two repaired runs gave 6.27 and 6.28 ns, A's four 6.28 to 6.33, a spread of 57 ps. The multiply-add sets the slow period in all of them.
- **Wires for the second port.** The lanes of the sums come to 244 mm in D and 231 in A.

**What D costs**

- **Registers in the loader.** Its skew holds 12,288 flip-flops against 4,096 and takes 65,446 um2 against 20,819: 77% of the added cells. The second port adds 894 um2 at synthesis.
- **Macros' ground.** D's slice holds eight macros and A's four. The chip already holds both and lets half of A's rest, so this is no cost on the chip; the 7.0% is.
- **Clock.** 64 pJ more a clock at rest: 44 in the clock tree, 11 in the loader's skew.
- **Energy at 2 vectors a tile.** Both slices do 128 products a clock, so D carries its larger clock and loader for the same work: 0.72 pJ more a product, 0.50 of it the array at rest. At 16 vectors D uses every slot and A half; the clock is spread over twice the products and D comes out 5% lower.
  D could take a new tile every 4 clocks and not 8, which would spread it further. That was not run.

The routed gates gave 800 correct sums of 800 for D and 544 of 544 for A. Energy is from their activity: the same operands and programs, typical library, 25 C, a 7 ns clock (`sim.sh`). The SRAM's accesses add 0.13 pJ to each.
D's typical period is the SRAM read as half a clock, 4 ps over the macro's own cycle. We estimate one buffer for each hold path missed at fast, in a change after routing; asking the flow for 30 ps instead put in 23,225.

## Area of a 64x64 array

An analytical estimate from A's first routed parts, INT8 only (`array_area.py`), at 60% cell use:

| | Standard cells, mm2 | of which loader skew | With 64 macros, mm2 |
|---|---:|---:|---:|
| A's array | 4.92 | 0.84 | 11.8 |
| D's array | 5.95 | 1.87 | 13.5 |

The engine already charges the loader, so the floorplan adds nothing to D's 788 mm2 at this level of detail.

## Which floorplans route

All at 60% cell use, before any repair of loads.

| Run | Columns | Core, um | Overflow, early | Overflow, after the clock tree | Metal 4, metal 6 in use | Wire, m | Period before routing |
|---|---:|---|---:|---:|---|---:|---:|
| **flat**: facing, 130 um wider, two macros across | 8 | 510 x 2,845 | 0 | **0** | 46%, 42% | 8.18 | **6.22 ns** |
| **facing**, 60 um wider, one across | 8 | 442 x 3,298 | 0, after over 30 passes | stopped at 27 of 50 passes | 58%, 57% (early) | 9.51 (early) | 6.47 ns |
| **sides** | 8 | 381 x 3,819 | 3 tracks, at the outer edge above the upper macros, where weight and sum pins share a row | **5** | 56%, 56% | 9.21 | 6.21 ns |
| facing, no wider | 4 | 280 x 2,834 | | 0 | 44%, 45% | 4.31 | 6.24 ns |
| sides | 4 | 280 x 2,834 | | 0 | 46%, 44% | 4.25 | 6.21 ns |
| old floorplan (control) | 4 | 280 x 2,834 | | 0 | 45%, 45% | 4.33 | 6.32 ns |
| stacked: C's floorplan (control) | 8 | 381 x 3,819 | **6,626**, most at the foot of the macro nearest the mesh | not reached | | | 6.50 ns |
| narrow: facing at that width | 8 | 381 x 3,819 | **5,426** | not reached | | | 6.29 ns |

"Early" is global routing of the placed block before its clock tree and timing repair. Period is the 6.2 ns asked plus the worst shortfall at the slow library, wires estimated, before routing.

- **C's read lanes double because the multiplexers sit by the mesh.** Both macros of a pair then send 64 lanes past every other pair. With the macros pin edge to pin edge and the multiplexers in the 28 um between them, a pair sends 64 lanes, as in A.
- **Wider cells give each column more vertical tracks.** At 41 um a column has 147 tracks on metal 4 and 147 on metal 6, and carries 128 weight wires, 32 of return and 32 of sums: 65% by hand, before anything else. At 58 um it is 46%. The block is lower by the same factor, so the bus is shorter too.
- **Facing alone does not do it; width does.** At C's width ("narrow") facing macros ended 5,426 tracks over in the early step, most of them where the bundles pass the macros. At 4 columns the old floorplan has no overflow either, because its macros stand only 4 deep, as A's do at 8 columns. C's own floorplan with D's loader ("stacked") ended 6,626 over. So facing took off a fifth, and 130 um of width all of it.
- "facing" at 442 um needed over 30 passes, and 9.51 m of wire where "flat" took 7.81 at the same early step. It is at the edge; "flat" is not.
- **The weights need two metal layers where they enter.** 1,024 pins do not fit over 8 columns on metal 6 alone at the pin tool's spacing.

## The runs before this one

| D, wide, 8 columns | Unrepaired, `flat8` | `flat8r`, 20% of margin | `flat8r30`, 30% |
|---|---:|---:|---:|
| Route violations | 0 | 0 | 0 |
| Loads and slews over: slow, typical | 424, 273 | 15, 15 | 0, 0 |
| Hold missed: slow, typical, fast | 0, 1, not timed | 0, 0, 65 | 0, 0, 22 |
| Period, slow | 6.32 ns | 6.27 | 6.28 |
| Cells, fill apart | 275,385 | 271,063 | 272,120 |
| pJ a multiply-add, no glitches, 16 and 2 vectors | not run | 2.28, 4.65 | 2.28, 4.66 |

- **`flat8`** drove pins at up to 6.7 times their load limit, so its delays were read past the library's tables and its 6.32 ns does not count. The clock-tree tool splits clock gates after the only repair of loads, and nothing repaired them again. A 4-column slice with facing macros, 6.30 ns, has the same fault at 152 pins.
- **`flat8r`** left 15 loads over by up to 5.2%, all long wires with one or two loads. Extracted, those nets carry 1.15 to 1.40 times the router's estimate. Hence the 30%, fixed for A and D before A's first result.
- 62,566 drivers in `flat8` have no extracted wire: 60,888 unused second outputs of flip-flops, 704 outputs of the last column to a neighbour the slice lacks, 974 dummy loads of the clock tree. None drives a gate.
- The RTL's sums are exact too: 1,504 of 1,504 in six programs (`check_rtl_d.sh`).

## Predictions against results

| | Predicted | Found |
|---|---|---|
| D1 | facing routes | early yes, with over 30 passes; after the clock tree stopped before it finished |
| D2 | flat routes, with less of metal 4 and 6 in use | yes |
| D3 | sides fails, at the upper macros | it fails by 5 tracks: 2 at the pin edge of an upper macro and 3 at the outer pin row. The place is mostly a **miss** |
| D4 | 6.2 to 6.4 ns before routing, all three | flat 6.22, sides 6.21; **miss** for facing, 6.47 |
| D5 | cells 4 to 8% over A | 6.8% after synthesis, 9.7% in the clean pair: a **miss** by a little |
| D6 | weight bus wire a multiplier twice A's, 4.6 mm | **miss**: 1.71 mm in flat and 2.43 in facing at 4 columns, against A's 2.32. Not explained: the block is lower and the placer is free to order the rows, but we did not check the cause |
| D7 | the old floorplan fails at 4 columns | **miss**: clean |
| D8 | sides over its tracks at 4 columns | **miss**: clean |
| D9 | facing at 4 columns: under 20 violations, 6.2 to 6.5 ns | 0 violations, 6.30 ns |
| D10 | stacked, 8 columns: over by 300 or more, at the foot of the macro nearest the mesh | 6,626 over, about half of it there |
| D11 | narrow, 8 columns: under 50 over | **miss**: 5,426 |
| D12 | repaired: under 20 violations left at slow | 15 at slow, the same 15 at typical; the target of 0 is missed |
| D13 | repaired: 0 route violations | 0 |
| D14 | repaired: 6.25 to 6.40 ns slow | 6.27 |
| D15 | 1,000 to 4,000 cells added | **miss**: 4,322 fewer, since placement was run again |
| D16 | hold clean at slow and typical | yes; 65 misses at fast |
| D17 | energy, no glitches: 2 vectors 10 to 25% over A, 16 vectors 10 to 20% under | +18%; -5% where 10 to 20% was predicted, a **miss** |
| D18 to D23 | the 40 ps hold rule | withdrawn before any result |
| D24 | flat8r30: 150 to 400 hold buffers after the clock tree | 359 |
| D25 | cells within 2% of flat8r, area within 1% | +0.4%, +0.3% |
| D26 | 6.24 to 6.36 ns slow | 6.28 |
| D27 | 0 to 5 loads and slews over | 0 |
| D28 | hold: 0 at slow and typical; 30 to 150 at fast, 40 ps at worst | 0 and 0; 22 at fast, 26 ps: fewer than predicted, a **miss** |
| D29 | 0 route violations | 0 |

D17 is taken against the wide A. Against A's first layout, the one the prediction named, it was +11% and -9%.

## Not done

- BF16, a block of 64 columns, and 50% cell use. In 64 columns the macros stand about three pairs deep, not four.
- "facing" at 442 um and the two controls at 8 columns were stopped in global routing after their clock trees.
- The macro's pins are our assumption (`make_macro.py`), all on one edge. Facing macros rely on that edge.
