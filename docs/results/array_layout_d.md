# Does split D's array route?

27 December 2026 (UTC); two controls and one floorplan still running. D is 64 rows with twice the sum ports and 16 weight rows loaded a clock ([fixed_area.md](fixed_area.md)). Predictions, written first: [array_layout_d.md](../predictions/array_layout_d.md). RTL, floorplans and commands: [README_D.md](../../physical/openroad/array_slice/README_D.md).

**It routes. An 8-column slice of D at 60% cell use finished detailed routing with 0 violations, and its period at the slow library with extracted wires is 6.32 ns, the same as A's.** The floorplan is "flat": the two macros of a column pair face each other, and the block is wider and lower. A 4-column slice with facing macros also finished with 0 violations, at 6.30 ns.
This is a layout of a slice in open tools. The routed gates were not simulated, and no 64-column block was laid out.

| Detailed routing | A | D, flat | D, facing, 4 columns |
|---|---:|---:|---:|
| Rule violations | 0 | 0 | 0 |
| Period, slow, extracted wires | 6.32 ns | 6.32 | 6.30 |
| Period, typical: logic / the macro's own cycle | 1.87 / 1.95 ns | 1.88 / 1.95 | 1.84 / 1.95 |
| Hold missed, slow | 4 paths, 17 ps | 0 | 4 paths, 32 ps |
| Hold missed, typical | 0 | 1 path, 6 ps | 5 paths, 12 ps |
| Clock skew, slow | 0.83 ns | 0.77 | 0.58 |
| Cells, um2 | 602,731 | 655,080 | 362,292 |
| Wire, mm | 5,861 | 6,463 | 3,402 |
| of it sums, all lanes | 247 | 235 | 103 |

The multiply-add sets the slow period in all three. In flat the SRAM read as half a clock takes 4.04 ns of the 6.32, and the weight bus 2.76. The sums' wiring did not grow with the second port.

The RTL's sums are exact: 1,504 of 1,504 in six programs with 4 columns, both register options, no port conflict. A seventh program with one block too few fails, as it must (`check_rtl_d.sh`).

## Runs, all at 60% cell use, NanGate45

| Run | Columns | Core, um | Overflow, early | Overflow, after the clock tree | Metal 4, metal 6 in use | Wire, m | Period before routing |
|---|---:|---|---:|---:|---|---:|---:|
| **flat**: facing, 130 um wider, two macros across | 8 | 510 x 2,845 | 0 | **0** | 46%, 42% | 8.18 | **6.22 ns** |
| **facing**, 60 um wider, one across | 8 | 442 x 3,298 | 0, after over 30 passes | still iterating | 58%, 57% (early) | 9.51 (early) | 6.47 ns |
| **sides** | 8 | 381 x 3,819 | 3 tracks, at the outer edge above the upper macros, where weight and sum pins share a row | **5** | 56%, 56% | 9.21 | 6.21 ns |
| facing, no wider | 4 | 280 x 2,834 | | 0 | 44%, 45% | 4.31 | 6.24 ns |
| sides | 4 | 280 x 2,834 | | 0 | 46%, 44% | 4.25 | 6.21 ns |
| old floorplan (control) | 4 | 280 x 2,834 | | 0 | 45%, 45% | 4.33 | 6.32 ns |
| stacked: C's floorplan (control) | 8 | 381 x 3,819 | still over its tracks after 11 passes | not reached | | | 6.50 ns |
| narrow: facing at that width | 8 | 381 x 3,819 | still over its tracks after 11 passes | not reached | | | 6.29 ns |

"Early" is global routing of the placed block before its clock tree and timing repair. Period is the 6.2 ns asked plus the worst shortfall at the slow library, wires estimated, before routing. A and C are from [array_layout.md](array_layout.md): A 6.24, C 6.26 and 316 tracks over.

## Why

- **C's read lanes double because the multiplexers sit by the mesh.** Both macros of a pair then send 64 lanes past every other pair. With the macros pin edge to pin edge and the multiplexers in the 28 um between them, a pair sends 64 lanes, as in A.
- **Wider cells give each column more vertical tracks.** At 41 um a column has 147 tracks on metal 4 and 147 on metal 6, and carries 128 weight wires, 32 of return and 32 of sums: 65% by hand, before anything else. At 58 um it is 46%. The block is lower by the same factor, so the bus is shorter too.
- **Not proven yet: that facing is what does it.** At 4 columns the old floorplan has no overflow either, because its macros stand only 4 deep, as A's do at 8 columns. The control that decides, D at 8 columns in C's own floorplan ("stacked") against facing at that same width ("narrow"), had not finished: both were still over their tracks after 11 passes of 50. So width, not facing alone, may be what decides.
- "facing" at 442 um needed over 30 passes, and 9.51 m of wire where "flat" took 7.81 at the same early step. It is at the edge; "flat" is not.
- **The weights need two metal layers where they enter.** 1,024 pins do not fit over 8 columns on metal 6 alone at the pin tool's spacing.

## Area of a 64x64 array

An analytical estimate from A's routed parts, INT8 only (`array_area.py`), at 60%:

| | Standard cells, mm2 | of which loader skew | With 64 macros, mm2 |
|---|---:|---:|---:|
| A's array | 4.92 | 0.84 | 11.8 |
| D's array | 5.95 | 1.87 | 13.5 |

Synthesis at 8 columns gives 560,452 um2 for A, 561,346 for C and 598,760 for D: D is 6.8% over A, nearly all of it the loader's skew registers. The ports cost 894 um2.
Facing macros take the same area as stacked ones. The flat block has the same area as the square-celled one. The engine already charges the loader; so the floorplan adds nothing to D's 788 mm2 at this level of detail. Had D needed 50% cell use, an array would have been 15.5 mm2.

## Predictions against results

| | Predicted | Found |
|---|---|---|
| D1 | facing routes | early yes, with over 30 passes; after the clock tree not finished |
| D2 | flat routes, with less of metal 4 and 6 in use | yes |
| D3 | sides fails at the upper macros, by a lot | it ends 5 tracks over at 8 columns, 3 at the outer pin row and 2 at the foot of an upper macro: right in direction, **miss** in size and mostly in place |
| D4 | 6.2 to 6.4 ns before routing, all three | flat 6.22, sides 6.21; **miss** for facing, 6.47 |
| D5 | cells 4 to 8% over A | 6.8% after synthesis, 8.7% as routed: a **miss** by a little |
| D6 | weight bus wire a multiplier twice A's, 4.6 mm | **miss**: 1.71 mm in flat and 2.43 in facing at 4 columns, against A's 2.32. Not explained: the block is lower and the placer is free to order the rows, but we did not check the cause |
| D7 | the old floorplan fails at 4 columns | **miss**: clean |
| D8 | sides over its tracks at 4 columns | **miss**: clean |
| D9 | facing at 4 columns: under 20 violations, 6.2 to 6.5 ns | 0 violations, 6.30 ns |
| D10, D11 | stacked and narrow at 8 columns | running |

## Not done

- facing at 442 um after its clock tree, and the two 8-column controls, were still in global routing.
- The routed gates were not checked against exact products (`sim.sh`), as A's were.
- 50% cell use was not needed and not run.
- No energy, no BF16, and no 64-column block. In 64 columns the macros stand about three pairs deep, not four; that was not laid out.
- The slice's macro has assumed pins (`make_macro.py`), all on one edge. Facing macros rely on that edge.
