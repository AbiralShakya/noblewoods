# Prediction: does an 8-column slice speak for a 64-column array?

Written on 27 December 2026 (UTC), before any synthesis, placement or routing of the slices named here. Nothing below is a result. Results and misses go to `docs/results/array_width.md`.

**What is run.** A (64 rows, one sum macro a column pair, 8 weight rows loaded a clock) and D (64 rows, two macros a pair, 16 rows a clock), INT8, at 4, 8 and 16 columns, all by `physical/openroad/array_slice/flow_d.tcl` with `MARGIN=20`, 60% cell use and 6.2 ns asked at the slow library. Fit on 4 and 8, test on 16, then extend to 64.

**What I have seen.** The unrepaired A at 8 columns, D at 8 and D at 4 (`results/*.json` there). Numbers for 16 columns below come from those three. The repaired runs at 4 and 8 will give their own fit, by the same forms, and 16 is scored against both.

## Shapes, chosen before the runs

- **D.** The core width W follows from one rule: a column of the mesh is as wide as in the 8-column slice, 55.5 um. With `S` the cell area after synthesis and the activation triangle's 76,544 um2 beside the mesh, `W = 55.5 C / (1 - 76544 / S)`. That is about 288 um at 4 columns and 952 at 16, so `WIDER` is near 12 and 234. At 4, 8 and 16 the macro pairs then stand 1, 2 and 4 across and always two deep, with 68 to 75 um beside them. At 64 columns the same rule gives 16 across and two deep. **Only the number of columns changes.**
- **A.** `WIDER=0`, as the rules say. 8 and 16 columns have the same column, 40 um, and macros four deep. At 4 columns the floorplan's least width, one macro and 70 um, is wider than four columns: the column becomes about 53 um and the mesh 1.9 mm high, not 2.5. **So A at 4 columns differs in shape as well as in width**, and forms with a height in them use the height.

## What grows with columns

C columns, LR rows loaded a clock, H the height of the mesh, W the width of the core. "Bits" are the loader's skew registers, `8 (LR C (C+1)/2 + C LR (LR-1)/2)`: 5,120, 12,288 and 32,768 for D; 64 is under the table.

| Quantity | Form | Why | Fitted |
|---|---|---|---|
| Cell area | a + b C + s bits(C) | The activation triangle and the control are there once; the mesh and sums are by column; the skew triangle is counted from the RTL, not fitted | a, b; s is measured as area by bit at 8 columns |
| Wire, cells of the mesh | a + b C, with a near 0 | Neighbours only | a, b |
| Wire, weight bus | a + b C at one height; A at 4 columns scaled by H | Each column has its own bus over the same height | a, b |
| Wire, activation skew | a | A triangle of rows | a |
| Wire, loader skew | k bits(C) | One hop a register | k |
| Wire, clock; and all the rest | a + b C | A trunk, then leaves by flip-flop | a, b |
| Metal 4 and 6 in use | a + b / C | Tracks and wires are both by column; the edge is shared by more columns | a, b |
| Period, multiply-add to multiply-add | a + b log2 C, b small | No wire in it is longer than a cell. The worst of more paths is a little worse | a, b |
| Weight bus, delay | a at one height | Its length is the height | a |
| Activation to the first column, and column to column | a | One hop, registered in every cell | a |
| Sums' return, delay | a at one height | As the bus | a |
| **Loader's enable to its clock gates** ("into_loader") | a + b W | **The one signal that is not registered as it crosses the columns:** stage k of every column's skew shares one enable flip-flop, so its wire is as long as the block is wide | a, b |
| Clock skew | a + b (W + H) | Difference of two ways through a tree that must span the block | a, b |

Bits at 64 columns: D 327,680 (16 x 2,080 + 64 x 120, by 8), A 147,456 (8 x 2,080 + 64 x 28, by 8). They grow with the square: 2.7 times more a column in D than at 8.

## Values for 16 columns

| | Quantity | A, 16 | D, 16 |
|---|---|---:|---:|
| W1 | Cell area as routed, um2 | 1,148,000 (within 2%) | 1,270,000 (within 2%) |
| W2 | All wire, m | 11.4 (within 5%) | 12.3 (within 5%) |
| W3 | Weight bus wire, m; mm a multiplier | 2.38; 2.32 | 1.39; 1.36 (the 4 and 8 points show an edge part I cannot explain, so within 20%) |
| W4 | Loader skew wire, m | 0.66 | 1.11 |
| W5 | Activation skew wire, m | 0.27 | 0.30 |
| W6 | Metal 4, metal 6 in use after global routing | 52%, 51% | 47%, 41% |
| W7 | Tracks over | 0 | 0 |
| W8 | Route violations | 0 | 0 |
| W9 | Period, slow, extracted wires, ns | 6.33 (6.25 to 6.45) | 6.33 (6.25 to 6.45) |
| W10 | Weight bus delay, slow, ns | 3.2 | 2.8 |
| W11 | Activation path, slow, ns | 6.2 to 6.3 | 6.2 to 6.3 |
| W12 | Loader's enable, slow, ns | 3.6 | the line through 4 and 8 gives 7.5. The tool stops working on a path once it fits, so 5.12 at 8 columns is not its best; I expect it to be pulled under 6.3 |
| W13 | Clock skew, slow, ns | 0.92 | 1.1 (0.9 to 1.2) |
| W14 | Load, slew and hold violations left, slow and typical | under 40 | under 40 |

At 4 columns, A: cells 338,000 um2, period 6.25 to 6.40, bus 2.6 ns, skew 0.6. D: as the unrepaired slice within 2% of area and 0.1 ns.

## What I expect at 64

- Cells, wire, tracks, the bus and the activation path: 8 columns speak for 64 once the two triangles are counted apart.
- **They do not for two things.** The loader's enable must cross 3.6 mm in D in one clock: 4.5 to 5 ns at best by about 1 ns a mm, and 22 by the line through 4 and 8. The clock's skew spans a block twice as wide as it is high.
- Three widths cannot test a form with three constants, and 16 to 64 is a factor of four.

**The claim fails** if D at 16 columns is over its tracks or keeps route violations while A does not, or if its period is over 2% longer than A's at 16 columns.

### Added at 01:16 UTC, all four slices in placement, none through its clock tree

Seen: cell area after synthesis (A 317,909 and 1,059,596 um2 at 4 and 16 columns, D 335,041 and 1,154,558) and the floorplans. By the rule above `WIDER` is 11.8 for D at 4 columns and 233.3 at 16: cores of 291 x 2,716 and 952 x 2,962 um. A: 280 x 2,324 and 694 x 3,209.

"Worst congestion" has two measures here, both from the global router's own cells after repair, metal 4 and 6 together, tracks used over tracks there:

| | Measure | Form | At 16 against 8 |
|---|---|---|---|
| W15 | The fullest horizontal cut through the whole block | constant | within 3 points |
| W16 | The fullest window of 42 by 42 um | constant; the largest of more windows may be a little more | within 5 points |

### Added at 01:41 UTC: what the repaired A slices at 4 and 8 columns predict for 16, whose detailed routing has not finished

Made by `width_forms.py`, the forms unchanged. A at 4 columns has a wider column than at 8 (53 um against 40), so I expect the forms without a height in them, the mesh's wire and the metal in use first of all, to miss.

| Design | Quantity | 4 | 8 | Fit at 16 | Fit at 64 |
|---|---|---:|---:|---:|---:|
| A | cells, um2 | 334,632 | 600,095 | 1,148,548 | 4,930,038 |
| A | wire: mesh cells, mm | 1,167 | 3,313 | 7,604 | 33,349 |
| A | wire: weight bus, mm | 421 | 1,176 | 2,314 | 11,487 |
| A | wire: activation skew, mm | 293 | 285 | 289 | 289 |
| A | wire: loader skew, mm | 10.29 | 232 | 389 | 4,672 |
| A | wire: clock, mm | 234 | 388 | 695 | 2,539 |
| A | wire: the rest, mm | 262 | 466 | 873 | 3,317 |
| A | metal 4 in use, % | 37.44 | 52.57 | 60.13 | 65.81 |
| A | metal 6 in use, % | 22.10 | 48.72 | 62.03 | 72.01 |
| A | fullest cut, metal 4 and 6, % | 71.50 | 84.10 | 77.80 | 77.80 |
| A | fullest 42 um window, metal 4 and 6, % | 84.90 | 95.40 | 90.15 | 90.15 |
| A | period, slow, ns | 6.20 | 6.28 | 6.37 | 6.53 |
| A | weight bus, slow, ns | 2.66 | 3.37 | 3.48 | 4.32 |
| A | activation path, slow, ns | 6.17 | 6.22 | 6.19 | 6.19 |
| A | sums' return, slow, ns | 4.24 | 4.16 | 4.94 | 6.13 |
| A | loader's enable, slow, ns | 1.89 | 2.10 | 2.87 | 7.41 |
| A | clock skew, slow, ns | 0.47 | 1.07 | 1.32 | 2.99 |

### Added at 01:41 UTC: the same for D, whose 16 columns are still in detailed routing

| Design | Quantity | 4 | 8 | Fit at 16 | Fit at 64 |
|---|---|---:|---:|---:|---:|
| D | cells, um2 | 358,752 | 652,507 | 1,273,596 | 5,940,276 |
| D | wire: mesh cells, mm | 1,475 | 3,714 | 8,193 | 35,064 |
| D | wire: weight bus, mm | 593 | 884 | 1,466 | 4,959 |
| D | wire: activation skew, mm | 353 | 312 | 332 | 332 |
| D | wire: loader skew, mm | 150 | 428 | 1,052 | 10,519 |
| D | wire: clock, mm | 294 | 481 | 857 | 3,109 |
| D | wire: the rest, mm | 430 | 617 | 991 | 3,234 |
| D | metal 4 in use, % | 43.24 | 45.97 | 47.34 | 48.36 |
| D | metal 6 in use, % | 42.15 | 41.68 | 41.45 | 41.27 |
| D | fullest cut, metal 4 and 6, % | 84.10 | 81.30 | 82.70 | 82.70 |
| D | fullest 42 um window, metal 4 and 6, % | 96.60 | 95.50 | 96.05 | 96.05 |
| D | period, slow, ns | 6.24 | 6.29 | 6.35 | 6.47 |
| D | weight bus, slow, ns | 2.83 | 3.01 | 2.92 | 2.92 |
| D | activation path, slow, ns | 6.22 | 6.19 | 6.20 | 6.20 |
| D | sums' return, slow, ns | 4.19 | 4.64 | 4.42 | 4.42 |
| D | loader's enable, slow, ns | 1.99 | 2.85 | 4.61 | 15.22 |
| D | clock skew, slow, ns | 0.64 | 0.80 | 1.05 | 2.57 |

### Added at 01:50 UTC: A again in D's shape ("W"), before any of its runs

Seen: A at 16 columns routes, 0 violations, 6.27 ns. Its wire misses the fit by 12 to 129% part by part: the slice at 4 columns has another shape, so the two points do not differ by columns alone, and A could not be tested. **The change:** A with a mesh column 55.5 um wide at 4, 8 and 16 columns, `WIDER` 16.4, 146.5 and 267.3 by the rule used for D. Its macros then stand 1, 2 and 4 across and two deep, as D's. Same flow, plan `stacked`. It also compares A with D at one shape. The runs above stay.

| | Quantity | W at 16 |
|---|---|---:|
| W17 | Rule violations, tracks over | 0, 0 |
| W18 | Period, slow, ns | 6.27 (6.22 to 6.32) |
| W19 | Fit from 4 and 8 against 16: cell area, all wire | within 2%, within 5% |
| W20 | Fit against 16: mesh wire; bus and loader skew added up | within 5%; within 10% |
| W21 | The bus and the loader's skew apart | miss by over 10%: the placer decides where the last skew register stands, so wire moves from one to the other |
| W22 | Clock skew against its fit | miss by over 20%: it went 0.47, 1.07, 0.67 in A with no order |
| W23 | D's all wire over W's at 16 | 1.10 to 1.20 |

### Added at 02:13 UTC: what W at 4 and 8 columns predicts for 16, still in detailed routing

| Design | Quantity | 4 | 8 | Fit at 16 | Fit at 64 |
|---|---|---:|---:|---:|---:|
| W | cells, um2 | 333,429 | 593,360 | 1,129,666 | 4,807,932 |
| W | wire: mesh cells, mm | 1,174 | 2,705 | 5,768 | 24,144 |
| W | wire: weight bus, mm | 458 | 1,002 | 2,089 | 8,615 |
| W | wire: activation skew, mm | 307 | 305 | 306 | 306 |
| W | wire: loader skew, mm | 13.26 | 77.00 | 169 | 2,022 |
| W | wire: clock, mm | 208 | 341 | 609 | 2,215 |
| W | wire: the rest, mm | 206 | 387 | 749 | 2,921 |
| W | metal 4 in use, % | 36.40 | 42.51 | 45.56 | 47.86 |
| W | metal 6 in use, % | 20.62 | 19.15 | 18.41 | 17.86 |
| W | fullest cut, metal 4 and 6, % | 68.80 | 75.30 | 72.05 | 72.05 |
| W | fullest 42 um window, metal 4 and 6, % | 84.00 | 79.60 | 81.80 | 81.80 |
| W | period, slow, ns | 6.27 | 6.25 | 6.22 | 6.18 |
| W | weight bus, slow, ns | 2.72 | 2.84 | 2.78 | 2.78 |
| W | activation path, slow, ns | 6.21 | 6.20 | 6.20 | 6.20 |
| W | sums' return, slow, ns | 4.25 | 4.25 | 4.25 | 4.25 |
| W | loader's enable, slow, ns | 1.94 | 1.81 | 1.55 | -0.04 |
| W | clock skew, slow, ns | 0.48 | 0.55 | 0.69 | 1.55 |

### Added at 02:24 UTC: 16 columns once more at MARGIN=30, before the runs

Seen: A in D's shape at 16 columns with `MARGIN=20`: 6.30 ns slow, 2 pins over their load limit, at most 1.05 times. D the same: 6.30 ns, 31 and 2 over load and slew, at most 1.10 times, 6 hold misses at typical. Both 8-column slices became clean at 30 (6.32 and 6.28 ns), by the same flow. Now both at 16, nothing else changed, one round, whatever is left.

A pin at 1.10 times its limit after a margin of 20% was 1.38 times its estimate. At 30% the same pin would end at 0.96.

| | Quantity | A in D's shape | D |
|---|---|---:|---:|
| W24 | Over load, slow and typical | 0, 0 | 0 to 3 |
| W25 | Over slew | 0 | 0 to 2 |
| W26 | Hold missed, slow and typical: the margin on hold is still 5 ps | 0 to 3 | 1 to 10, by under 20 ps |
| W27 | Rule violations | 0 | 0 |
| W28 | Period, slow, ns | 6.30 (6.24 to 6.38) | 6.30 (6.24 to 6.38); within 1.5% of A's |
| W29 | Cells against 20 | +0.2 to 1.5% | +0.2 to 1.5% |
