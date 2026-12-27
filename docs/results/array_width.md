# Does an 8-column slice speak for 64 columns?

27 December 2026 (UTC). A and D of [fixed_area.md](fixed_area.md), INT8, 64 rows, at 4, 8 and 16 columns, one repaired flow. Predictions, written first, with the fits from 4 and 8 committed before the timing and wire of 16 were read: [array_width.md](../predictions/array_width.md). Scripts: [repro/array_width](../../repro/array_width/README.md).

**At 16 columns and one shape, D routes with 0 violations at 6.36 ns, slow library, against A's 6.29: 1.1% longer.** Both are inside every load and slew limit. A has no hold miss, so it is clean. **D is not: 2 hold misses at slow and 9 at typical are left, 22 ps at worst**, all but one from one column's last sums to the register beside them.
Area and period at 16 columns follow from 4 and 8 within 2%. Clock skew and the split of the loader's wire do not. **The loader's enable, one wire across all columns, is the thing that a slice hides: as laid out it would miss the clock from about 26 columns in D, by a straight line, an estimate.**
Every figure is a layout with extracted wires in open tools, unless marked. Nothing was laid out at 64 columns.

## A and D as in the chip files, `MARGIN=20`

| | A, 4 | A, 8 | A, 16 | D, 4 | D, 8 | D, 16 |
|---|---:|---:|---:|---:|---:|---:|
| `PLAN`, `WIDER` | stacked, 0 | stacked, 0 | stacked, 0 | facing, 11.8 | facing, 130 | facing, 233.3 |
| Core, um | 280 x 2,324 | 369 x 3,147 | 694 x 3,209 | 291 x 2,716 | 509 x 2,845 | 952 x 2,962 |
| Mesh column, um | 53 | 40 | 40 | 55 | 56 | 56 |
| Route violations; tracks over | 0; 0 | 0; 0 | 0; 0 | 0; 0 | 0; 0 | 0; 0 |
| **Period, slow, ns** | 6.20 | 6.28 | **6.27** | 6.24 | 6.29 | **6.30** |
| Period, typical, logic, ns (the macro's own cycle is 1.95) | 1.83 | 1.85 | 1.84 | 1.85 | 1.85 | 1.97 |
| Over capacitance, slow / typical | 0 / 1 | 8 / 8 | 6 / 6 | 4 / 4 | 4 / 5 | 31 / 31 |
| Over slew, slow / typical | 0 / 0 | 6 / 0 | 1 / 0 | 2 / 0 | 3 / 0 | 2 / 0 |
| Worst, times its limit | 1.02 | 1.12 | 1.09 | 1.11 | 1.14 | 1.10 |
| Hold missed, slow / typical | 0 / 0 | 0 / 0 | 1 / 0 | 0 / 0 | 0 / 1 | 0 / 6 |
| Cells, um2 a multiplier | 1,307 | 1,172 | 1,101 | 1,401 | 1,274 | 1,225 |
| Wire, mm a multiplier | 9.3 | 11.4 | 10.3 | 12.9 | 12.6 | 12.2 |

D's hold misses are 12 ps at worst. At the typical library D at 16 columns has two paths of 1.97 ns, over the macro's 1.95.

## The test at 16 columns

Fit on 4 and 8, forms fixed before the runs.

| Design | Quantity | 4 | 8 | Fit at 16 | Found at 16 | Residual | Fit at 64 |
|---|---|---:|---:|---:|---:|---:|---:|
| A in D's shape | cells, um2 | 333,429 | 593,360 | 1,129,666 | 1,126,239 | -0.3% | 4,807,932 |
| A in D's shape | wire: mesh cells, mm | 1,174 | 2,705 | 5,768 | 5,995 | +3.9% | 24,144 |
| A in D's shape | wire: weight bus, mm | 458 | 1,002 | 2,089 | 1,654 | -20.9% | 8,615 |
| A in D's shape | wire: activation skew, mm | 307 | 305 | 306 | 388 | +26.6% | 306 |
| A in D's shape | wire: loader skew, mm | 13.26 | 77.00 | 169 | 305 | +80.7% | 2,022 |
| A in D's shape | wire: clock, mm | 208 | 341 | 609 | 593 | -2.7% | 2,215 |
| A in D's shape | wire: the rest, mm | 206 | 387 | 749 | 788 | +5.2% | 2,921 |
| A in D's shape | metal 4 in use, % | 36.40 | 42.51 | 45.56 | 41.59 | -8.7% | 47.86 |
| A in D's shape | metal 6 in use, % | 20.62 | 19.15 | 18.41 | 16.43 | -10.8% | 17.86 |
| A in D's shape | fullest cut, metal 4 and 6, % | 68.80 | 75.30 | 72.05 | 78.20 | +8.5% | 72.05 |
| A in D's shape | fullest 42 um window, metal 4 and 6, % | 84.00 | 79.60 | 81.80 | 76.20 | -6.8% | 81.80 |
| A in D's shape | period, slow, ns | 6.27 | 6.25 | 6.22 | 6.30 | +1.1% | 6.18 |
| A in D's shape | weight bus, slow, ns | 2.72 | 2.84 | 2.78 | 2.81 | +1.2% | 2.78 |
| A in D's shape | activation path, slow, ns | 6.21 | 6.20 | 6.20 | 6.21 | +0.1% | 6.20 |
| A in D's shape | sums' return, slow, ns | 4.25 | 4.25 | 4.25 | 4.20 | -1.2% | 4.25 |
| A in D's shape | loader's enable, slow, ns | 1.94 | 1.81 | 1.55 | 2.76 | +78.4% | -0.04 |
| A in D's shape | clock skew, slow, ns | 0.48 | 0.55 | 0.69 | 0.87 | +24.7% | 1.55 |
| D | cells, um2 | 358,752 | 652,507 | 1,273,596 | 1,254,072 | -1.5% | 5,940,276 |
| D | wire: mesh cells, mm | 1,475 | 3,714 | 8,193 | 7,387 | -9.8% | 35,064 |
| D | wire: weight bus, mm | 593 | 884 | 1,466 | 1,448 | -1.2% | 4,959 |
| D | wire: activation skew, mm | 353 | 312 | 332 | 355 | +6.9% | 332 |
| D | wire: loader skew, mm | 150 | 428 | 1,052 | 1,447 | +37.5% | 10,519 |
| D | wire: clock, mm | 294 | 481 | 857 | 824 | -3.9% | 3,109 |
| D | wire: the rest, mm | 430 | 617 | 991 | 1,081 | +9.1% | 3,234 |
| D | metal 4 in use, % | 43.24 | 45.97 | 47.34 | 40.69 | -14.0% | 48.36 |
| D | metal 6 in use, % | 42.15 | 41.68 | 41.45 | 36.01 | -13.1% | 41.27 |
| D | fullest cut, metal 4 and 6, % | 84.10 | 81.30 | 82.70 | 78.90 | -4.6% | 82.70 |
| D | fullest 42 um window, metal 4 and 6, % | 96.60 | 95.50 | 96.05 | 92.00 | -4.2% | 96.05 |
| D | period, slow, ns | 6.24 | 6.29 | 6.35 | 6.30 | -0.8% | 6.47 |
| D | weight bus, slow, ns | 2.83 | 3.01 | 2.92 | 2.83 | -2.9% | 2.92 |
| D | activation path, slow, ns | 6.22 | 6.19 | 6.20 | 6.23 | +0.5% | 6.20 |
| D | sums' return, slow, ns | 4.19 | 4.64 | 4.42 | 4.72 | +7.0% | 4.42 |
| D | loader's enable, slow, ns | 1.99 | 2.85 | 4.61 | 4.35 | -5.7% | 15.21 |
| D | clock skew, slow, ns | 0.64 | 0.80 | 1.05 | 0.75 | -28.7% | 2.57 |

- **D is the fair test**: all three slices have the same column and macros two pairs deep, so only the columns change.
- **A is not.** The narrowest core that holds a macro is wider than four columns, so A at 4 has a wider column and a lower mesh. Its fit misses for that reason. So A was run again in D's shape, below; the table shows that one. A's own fit is in the predictions page, and missed 16 columns by 12 to 129% in its wire.
- **Loader.** The placer chooses where the last skew register of a column stands, so wire moves between "bus" and "loader skew". Added up, D has 186, 164 and 181 mm a column and A in D's shape 118, 135 and 122: no trend, and no better than 15%.
- **Skew has no trend**: 0.47, 1.07, 0.67 ns in A and 0.64, 0.80, 0.75 in D; it rises only in A in D's shape, 0.48, 0.55, 0.87. The form in W + H is wrong. The period did not follow it, since the worst path joins two neighbouring cells.

## A in D's shape

`WIDER` 16.4, 146.5 and 267.3: the same column of 55.5 um and macros two deep. This is the pair to compare at one shape.

| At 16 columns, `MARGIN=20` | A in D's shape | D | D over A |
|---|---:|---:|---:|
| Core, um | 957 x 2,313 | 952 x 2,962 | |
| Period, slow, ns | 6.296 | 6.300 | 1.00 |
| Cells, um2 a multiplier | 1,100 | 1,225 | 1.11 |
| Wire, mm a multiplier | 9.5 | 12.2 | 1.29 |
| Over load, slow / typical | 2 / 2 | 31 / 31 | |
| Over slew, slow / typical | 0 / 0 | 2 / 0 | |
| Hold missed, slow / typical | 0 / 0 | 0 / 6 | |

At 4 columns A in this shape is clean in every count, 6.27 ns; at 8 one pin is 2% over its load limit, 6.25 ns. **The doubled ports and the wider loader cost no period; they cost 11% of cells and 29% of wire.** D's block is also taller, for its second macro a pair, which A has elsewhere on the chip.

**Once more at `MARGIN=30`**, 16 columns, nothing else changed. At 8 columns this margin made both clean.

| | A in D's shape | D |
|---|---:|---:|
| Route violations; tracks over | 0; 0 | 0; 0 |
| Period, slow, ns | 6.29 | **6.36** |
| Period, typical, logic, ns (the macro's own cycle is 1.95) | 1.84 | 1.97 |
| Over load, slow / typical | 0 / 0 | 0 / 0 |
| Over slew, slow / typical | 0 / 0 | 0 / 0 |
| Hold missed, slow / typical | 0 / 0 | **2 / 9** |
| Worst hold, slow / typical, ps | none | 22 / 12 |
| Cells against `MARGIN=20` | +0.2% | +0.3% |
| Loader's enable, slow, ns | 2.57 | 4.54 |

What is left in D: all 9 misses at typical and one of the 2 at slow run from the last cell of column 8 to the register that holds the even column's sum for a clock (`g_s[4].u_even`); the other, 3 ps, is in the control. The flow repairs hold to 5 ps on the router's estimate of the wires, and that estimate was off by more. A few hold buffers there would do; we did not add them, and no further round was run.
At the typical library four paths of D take up to 1.97 ns, 1% over the macro's own cycle; the worst ends in the last row, column 3.

**Gates against exact products**, the routed netlist of this D, 7 ns a clock: with each cell's mean delay in this layout, 576 of 576 sums right with a tile every 4 clocks and 1,280 of 1,280 with 16 vectors a tile. A program with one block too few gives 512 of 512 wrong, as it must. Wire delays by net are not in it, so it says nothing about the hold misses.


## The one signal that grows: the loader's enable

Stage k of the weight skew in every column shares one enable flip-flop. It is the only signal that crosses the columns without a register. A has it too.

| Slow, ns, flip-flop to the latest clock gate | 4 columns | 8 | 16 | ns a mm of width, 8 to 16 | Meets 6.2 ns up to about |
|---|---:|---:|---:|---:|---:|
| D | 1.99 | 2.85 | 4.35 | 3.4 | **26 columns** |
| A in D's shape | 1.94 | 1.81 | 2.76 | 2.2 | **45 columns** |
| A, narrow columns | 1.89 | 2.10 | 2.50 | 1.2 | 90 columns |

The last column is a straight line through 8 and 16, an estimate: two points of a net that the tool did not work on, since it fitted. At 16 columns D's is a chain of 11 buffers that repair put in, each with 12 to 48 loads. So both arrays need something in D's shape before 64 columns, D first. In its own narrow shape A may do without: 4.9 ns at 64 by the same line.

**What it would cost: an estimate from the RTL's counts, not a design we have.** 64 columns, one array, INT8.

| | A register at every 16 columns | A buffered tree, no register |
|---|---|---|
| How | The enable's shift register is repeated in each of the four groups of columns. "Valid" enters 3 clocks before its weights and takes 0 to 3 of them to reach its group | A trunk over 3.6 mm for each of the 79 enables of D (71 of A), then the 16-column net as laid out |
| Flip-flops | D 150 more, A 126: 220 (188) for the four copies instead of 79 (71), and 9 for the way there. Under 0.05% of the array's | none |
| Delay a clock | that of a 16-column slice, 4.35 ns, if a hop of 0.9 mm is all that is added between registers | 0.7 flip-flop, 2.4 for 2.7 mm at the bus's 0.9 ns a mm, 3.6 for the last 16 columns: 6.7 ns, **too long unless the last part is rebuilt too** |
| Start of a tile | the loader must know 3 clocks ahead that weights come. If it cannot, a run of loads starts 3 clocks later, once; no tile after it waits | 0 clocks |
| Tiles one after another | every 4 clocks in D and 8 in A, as before: the copies are pipelined, and every enable keeps its place beside its weights | as before |

Data, activations and sums do not move, so the 4-clock spacing is untouched. The register is the safer of the two. Neither was written, simulated or laid out.

## To 64 columns

| Quantity | How far it can be trusted |
|---|---|
| Cell area | Best. The fit gives 4.93 mm2 for A and 5.94 for D, against 4.92 and 5.95 by hand from an 8-column slice ([array_layout_d.md](array_layout_d.md)). It missed 16 by 1.8 and 1.5%, both too high. The loader's triangle is counted, not fitted: 10% of D's cells at 8 columns, 13% at 16, 29% at 64 |
| Period of the multiply-add, activation path, weight bus | Flat from 4 to 16 columns, within 0.1 ns for the first two. Nothing in them is longer at 64, but D's block is then about a third taller, for the loader's triangle |
| Tracks | They fell with columns, 46% to 41% of metal 4 in D. No sign of trouble at 16. The triangle, 2.7 times larger a column, was not tested |
| Wire | Within 10% for the mesh. The loader's part, 15 m of 57 in D at 64, is worth no more than 30% |
| Clock skew | Not at all |
| Loader's enable | Fails in D from about 26 columns, in A in D's shape from about 45, if left as it is |

Three widths cannot test a form with three constants, and 16 to 64 is a factor of four.

## Predictions against results

| | Predicted for 16 | Found |
|---|---|---|
| W1 | cells 1.148 (A), 1.270 mm2 (D), within 2% | 1.127, 1.254: yes, both low |
| W2 | wire 11.4, 12.3 m, within 5% | 10.6: **miss**; 12.5: yes |
| W3 | bus 2.38, 1.39 m | 1.69: **miss**; 1.45: yes |
| W4 | loader skew 0.66, 1.11 m | 0.89, 1.45: **miss**, both |
| W5 | activation skew 0.27, 0.30 m | 0.31, 0.36: **miss** by 15 and 18% |
| W6 | metal 4, 6 at 52, 51% (A), 47, 41% (D) | 48, 35 and 41, 36: **miss**, less than predicted |
| W7, W8 | nothing over, no violations | yes |
| W9 | 6.33 ns, 6.25 to 6.45 | 6.27, 6.30: yes |
| W10 | bus 3.2, 2.8 ns | 2.90: **miss**; 2.83: yes |
| W11 | activation path 6.2 to 6.3 ns | 6.22, 6.23: yes |
| W12 | enable 3.6; D pulled under 6.3 | 2.50: **miss**; 4.35, without being pulled |
| W13 | clock skew 0.92, 1.1 ns | 0.67, 0.75: **miss**, both |
| W14 | under 40 limits and hold left | A 8 at slow and 6 at typical; D 33 and 37: yes |
| W15 | fullest cut within 3 points of 8 columns | 84 to 81, 81 to 79: yes, just |
| W16 | fullest window within 5 points | 95 to 86: **miss**, lower; 96 to 92: yes |
| W17 | A in D's shape: nothing over, no violations | yes |
| W18 | its period 6.22 to 6.32 ns | 6.30: yes |
| W19 | its fit: cells within 2%, all wire within 5% | 0.3 and 0.3%: yes |
| W20 | mesh wire within 5%, bus and loader skew together within 10% | 3.9%: yes; 13% under: **miss** |
| W21 | bus and loader skew apart miss by over 10% | 21 and 81%: yes |
| W22 | clock skew misses by over 20% | 25%: yes |
| W23 | D's wire 1.10 to 1.20 times that of A in its shape | 1.29: **miss** |
| W24 | `MARGIN=30`: over load 0 in A, 0 to 3 in D | 0, 0: yes |
| W25 | over slew 0; 0 to 2 | 0, 0: yes |
| W26 | hold 0 to 3 in A; 1 to 10 in D, under 20 ps | 0: yes; 11, 22 ps: **miss**, by a little |
| W27 | no rule violations | yes |
| W28 | 6.24 to 6.38 ns, D within 1.5% of A | 6.29, 6.36, 1.1%: yes |
| W29 | cells +0.2 to 1.5% | +0.2, +0.3%: yes |

## Not done

- A slice at 64 or 32 columns, BF16, and energy.
- Hold buffers for D's last 11 misses at 16 columns.
- An enable for the loader that reaches 64 columns.
