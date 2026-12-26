# Prediction: does the 128-row array still win once its feeding is laid out?

Written on 26 December 2026, before any synthesis, placement or routing of these blocks. Nothing below is a result. Results and misses go to `docs/results/array_layout.md`.

## What is built

Two slices of an INT8 weight-stationary array, the same RTL with other parameters, NanGate45, setup at the slow library (0.95 V, 125 C) and hold at the fast one:

| | 64 rows | 128 rows |
|---|---:|---:|
| Rows loaded a clock | 8 | 16 |
| Accesses to a column of sums a clock (4 KiB OpenRAM macros for each two columns) | 1 (1 macro) | 2 (2 macros) |
| Columns | 4, then 8, then wider if it fits | the same |

The engine gives the 128-row array both the wider loader and twice the sum accesses a column, at the same number of macros on the chip. Both are in the slice.

Each has: multiply-add cells with two weight registers; the loader's skew registers and its bus down each column; the triangle of activation registers at the edge; sum SRAM below the mesh with registers, bank select and the return wire up the whole column;
clock gates for each cell's weight, shadow weight and data; clock tree; power grid. Not in it: BF16, HBM, the vector lanes, the shared SRAM.

## Predictions, at 8 columns unless stated

| | Quantity | 64 rows | 128 rows | Why |
|---|---|---|---|---|
| L1 | Period, slow library | 6.4 ns | 6.6 ns, 0 to 6% longer | The multiply-add sets both. The long wires (2.3 and 4.6 mm) take about 1 and 2 ns of the slow clock, under a cell's 6 |
| L2 | Slow over typical period | 2.8 to 3.2 | the same | Cells, not wires |
| L3 | Standard-cell area a multiplier | 850 um2 | +18%, at 64 columns +4 to 5% | The activation triangle has R(R-1)/2 bytes whatever the width; the lane skew C n(n-1)/2 |
| L4 | Loader bus wire a multiplier | 2.3 mm | 4.6 mm | 8n wires past every cell |
| L5 | All wire a multiplier | 1 | 1.3 to 1.4 times | From L4 |
| L6 | Routed without violations | yes | yes at 60% utilization, but with the vertical layers over 60% full | 128 bus wires, 32 of return, 32 of sums, in a 36 um column |
| L7 | Energy a multiply-add at equal activity, loader apart | 1 | within 3% | |
| L8 | Energy to load a weight | 1 to 1.5 pJ | 1.8 to 2.2 times that | Every bus wire is the whole height |
| L9 | Clock skew, typical | 0.15 to 0.25 ns | 0.25 to 0.4 ns | Twice the height |
| L10 | Hold violations left after routing | under 20 | under 40 | |
| L11 | What is left of 1.149 at 16 users, Qwen4-35B-A3B | | 1.11 to 1.15 | Clock loss under 3%; the area must still fit |

What would overturn the headline: a 128-row period more than 10% longer than the 64-row one, a 128-row block that does not route at a utilization where the 64-row one does, or arrays that no longer fit four to the die.

The read-back distance of this RTL is R + 5 clocks and not the engine's R + 2: a register before the macro, one after it, and one so that two columns share a 64-bit macro. The same for both shapes.
