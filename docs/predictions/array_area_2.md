# What comes first: ports, loader, lanes or arrays. Prediction

Written on 26 December 2026, 8:10 PM Pacific, before any row below was priced. Seen: every table of [array_area.md](../results/array_area.md), and a skeptic's runs: twenty arrays with 32 ports each (0.84 of D on the hybrid model in INT8, 1.13 on Qwen3-8B), eleven and twelve arrays at D's area (0.87, 0.88 and 1.22, 1.14).

**The map.** A bare chip at the slices' area, 411 mm2: eight 64x64 arrays, 8 rows loaded, 32 ports an array, the baseline's lanes, 2 MiB of shared SRAM, its refresh buffer. About 45 mm2 go to one thing at a time: 16 rows loaded, lanes x1.6, or a ninth array with its ports; and twice the ports, which the engine gives for no area. Then the same again from the bare chip with the ports.

A tile of $M$ tokens takes $t = \max(M,\ R/r,\ 8CMA/P,\ RCAb/B)$ clocks, $b$ bytes a weight, $B$ the bus. On the bare chip, 8 arrays: $R/r = 8$, sums $2M$ in INT8 and $M$ in BF16, bus 6 clocks at $b = 1$ and 6 in BF16 with half the columns.

| | Tokens a tile | Binds on the bare chip | First | Next | Worth little |
|---|---:|---|---|---|---|
| Dense, INT8, 16 and 64 users | 16, 64 | sums | **ports**, 1.2 to 1.6 | arrays | lanes; loader at 64 |
| Dense, INT8, 1 user | 1 | loader | **loader**, 1.2 to 1.35 | nothing: the bus | ports, arrays, lanes |
| Dense, BF16, 16 users | 16 | multipliers and sums, level | **arrays**, 1.08 to 1.12 | arrays | ports, lanes |
| Hybrid, INT8, 16 users | experts 1.3, dense 16 | loader and sums | **ports**, 1.2 | loader and lanes, within 3 points | arrays |
| Hybrid, INT8, 1 user | 1 | loader | **loader** | lanes | arrays |
| Hybrid, INT8, 64 users | experts 2, dense 64 | sums | **ports** | lanes | loader |
| Hybrid, BF16, 16 users | experts 1.3 | loader | **loader** | lanes, arrays level | ports |

**The 1.22 chip with the routed BF16 cell** (5,893 um2 for 4,880): 55 mm2 more, so lanes x2.25: **1.17 to 1.19** times D. With 5,491: x2.6, 1.20. With 8% on every cell: x2.75, 1.21.
**At x1.29 a side** D over A keeps its order in about 88 of 100, the larger chip over D in about 70.
**At our library's own periods** all chips lose 40 to 45% with today's pipelines; ratios move by under 3%.
