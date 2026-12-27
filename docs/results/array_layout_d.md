# Does split D's array route?

27 December 2026 (UTC), in progress. D is 64 rows with twice the sum ports and 16 weight rows loaded a clock ([fixed_area.md](fixed_area.md)). Predictions, written first: [array_layout_d.md](../predictions/array_layout_d.md). RTL, floorplans and commands: [README_D.md](../../physical/openroad/array_slice/README_D.md).

**Global routing of the slice has no overflow at 60% cell use, 8 columns, when the two macros of a column pair face each other and the block is wider and lower ("flat").** This is a layout stopped after global routing: no detailed routing has finished, so there are no design-rule checks and no extracted wires yet.

The RTL's sums are exact: 1,504 of 1,504 in six programs with 4 columns, both register options, no port conflict. A seventh program with one block too few fails, as it must (`check_rtl_d.sh`).

## Runs, all at 60% cell use, NanGate45

| Run | Columns | Core, um | Overflow, early | Overflow, after the clock tree | Metal 4, metal 6 in use | Wire, m | Period before routing |
|---|---:|---|---:|---:|---|---:|---:|
| **flat**: facing, 130 um wider, two macros across | 8 | 510 x 2,845 | 0 | **0** | 46%, 42% | 8.18 | **6.22 ns** |
| **facing**, 60 um wider, one across | 8 | 442 x 3,298 | 0, after over 30 passes | still iterating | 58%, 57% (early) | 9.51 (early) | 6.47 ns |
| **sides** | 8 | 381 x 3,819 | 3 tracks, at the outer edge above the upper macros, where weight and sum pins share a row | still iterating | 55%, 53% (early) | 8.80 (early) | 6.21 ns |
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
| D3 | sides fails at the upper macros | **miss**: 3 tracks over early, at the pin row on the outer edge and not at the macros |
| D4 | 6.2 to 6.4 ns before routing, all three | flat 6.22, sides 6.21; **miss** for facing, 6.47 |
| D5 | cells 4 to 8% over A | 6.8% after synthesis |
| D6 | weight bus twice A's | not measured |
| D7 | the old floorplan fails at 4 columns | **miss**: clean |
| D8 | sides over its tracks at 4 columns | **miss**: clean |
| D9 | facing at 4 columns, detailed routing | running |
| D10, D11 | stacked and narrow at 8 columns | running |

## Not done

- Detailed routing of flat (8 columns) and facing (4 columns) was running when this was written. Until one ends without violations, "routes" means global routing only.
- 50% cell use was not needed and not run.
- No energy, no gate-level simulation of the routed netlist, no BF16, and no 64-column block. In 64 columns the macros stand about three pairs deep, not four; that was not laid out.
- The slice's macro has assumed pins (`make_macro.py`), all on one edge. Facing macros rely on that edge.
