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

## Added before any layout of design C (26 December 2026)

A study of fixed area says that the gain credited to 128 rows may be a gain of sum ports: 64x64 arrays with twice the macros in use a clock simulate at 365.6 tokens/s against 351.2 for 128x64 and 305.6 for today's. The engine charges nothing for the added lanes. So there are three designs, laid out in this order: **A**, 64 rows, one macro for two columns; **C**, 64 rows, two macros, 8 rows loaded a clock; **B**, 128 rows, two macros, 16 rows a clock.

Known when this was written: cell area after synthesis of A and B at 4 columns (315,000 and 788,000 um2, macros apart), and that a multiply-add with the swap mux in front of it missed 6 ns by 1.3 before repair. The mux is gone since.

The slice of A holds one macro for two columns and that of C two. The chip already has both, and lets one of them rest. So a macro's own area is not a cost of C on the chip; its wires, multiplexers and clock are.

| | Quantity | C against A | Why |
|---|---|---|---|
| C1 | Period, slow library | within 2% | The cell sets it. A read leaves the macro half a clock and 1.6 ns after the edge, and is caught beside the macros |
| C2 | Cells, macros apart | +1% or less | 64 multiplexers, 9 more for the address and two gates for each two columns |
| C3 | Added wire | 64 read lanes for each two columns, as long as one macro and its channel, 0.25 mm. The write lanes are shared and the lanes to the array do not double: A already has one lane for reads and one for writes, each used every other clock. Over the chip 2,048 pairs of lanes, under 1 mm2 of metal 6 and not 10 |
| C4 | Violations, overflow | none | |
| C5 | Energy a multiply-add at full use | 10 to 20% lower than A at its half use | The idle clock is spread over twice the products |
| C6 | C against B | a multiplier takes 15% less cell area at 8 columns, and its bus wire is half | L3, L4 |

What would overturn C: a period over 5% longer than A's, or lanes that do not route in the width of the columns.

### The write-back distance

The RTL study of design C writes a sum 67 clocks after it is read (one 64-bit register for each pair of columns, bank by the lowest bit of the token number). This RTL now has that form (X = 0, R + 3 clocks) beside the first one (X = 1, R + 5, a register on each side of the macros). Both are free of conflicts.

| | Quantity | X = 0 | X = 1 | Why |
|---|---|---|---|---|
| C7 | Period, slow library, 64 rows | 6.8 to 7.5 ns, set by the SRAM read | 6.2 to 6.4, set by the cell | Read data leave the macro half a clock and 1.61 ns after the edge and then climb 2.5 mm of column: T/2 > 1.6 + 1.5 + 0.3 |
| C8 | The same, 128 rows | 8 to 10 ns | 6.2 to 6.6 | 5 mm of column |

So I expect the two extra registers (128 bits for each pair of columns, 4,096 an array) to be worth their place in all three designs.

### After C failed to route, before the next runs (26 December 2026)

Seen by now: A routes at 60% utilization, 8 columns, without violations: 6.32 ns slow. C, placed the same way, closes 6.26 ns before routing and then fails global routing: 316 tracks over, 206 on metal 4 and 102 on metal 6, all on one line across the block, at the foot of the macro nearest the mesh. C3 and C4 are misses: the placer sets the multiplexers up by the mesh, so the read lanes do double past seven macros. B, 4 columns, closes 6.21 ns before routing once 123 clock pins are moved off far leaves.

| | Quantity | Prediction |
|---|---|---|
| C9 | C, 60 um wider at the same area (the channel beside the macros 210 um and not 150) | routes, under 20 violations before the last pass, 6.2 to 6.5 ns |
| C10 | C, 4 columns | fails too, or routes with metal 4 over 60% full: its channel is 70 um |
| L12 | B, 4 columns, routed | 6.2 to 6.5 ns slow, no violations, hold under 20 |

## Floorplans for C, and design D (26 December 2026, before any of them was placed)

**D**: 64 rows, two sum accesses, 16 rows of weights loaded a clock. The fixed-area study gives it 491 tokens/s against 305.6, in simulation, with no layout behind it.

Known now: A's vertical layers are 52% (metal 4) and 50% (metal 6) full at 60% cells, C's 53 and 55%. A's weight bus is 2.32 mm a multiplier, 64 wires a column.

Three floorplans, all 8 columns, 60% cells, the same area for the same design, asked for 6.2 ns at the slow library:

- **wide**: macros in one stack below the mesh, the block 60 um wider and lower, so that the channel beside them is 210 um.
- **foot**: the first floorplan, with each pair's bank multiplexers fixed beside its two macros, so that one lane and not two climbs past the others.
- **split**: bank 0 below the mesh and bank 1 above it. Each stack is as deep as A's. A write lane then climbs the columns beside the read lane.

| | Quantity | Prediction |
|---|---|---|
| C11 | C, wide | routes; 6.2 to 6.5 ns |
| C12 | C, foot | routes; 6.2 to 6.5 ns; the same tracks as A within 5% |
| C13 | C, split | routes; the climbing lanes add 0.6 mm of wire a pair of columns for each bit, 5% of all wire |
| D1 | D at 60%, any of the three | **does not route**: 64 more wires a column fill half of what metal 4 and 6 have left, about 75% full on average and over 100% in places |
| D2 | D, the cell use at which it routes | 50%, so 20% more core for the mesh and its feeding |
| D3 | D, period | 6.3 to 6.6 ns, set by the cell; the bus at 3.2 to 3.6 |
| D4 | D, bus wire a multiplier | 4.6 mm; the loader takes 38 to 42% of all wire |
| D5 | D, cells apart from C's | the loader's skew registers double: +4% |

## A through the common flow (26 December 2026, before it was run)

Until now A was repaired once after placement and once on global-route wires, and D twice on them with a last repair, 5 ps of hold to spare, the typical library in the loop and its top pins on two layers. One flow now takes every design: `flow_d.tcl` with `MARGIN=20`, 60% cells, 6.2 ns asked at the slow library, the netlist A had.

Known: A by its own repair flow closes 6.20 ns before detailed routing with 796,642 um2 of cells and macros, 1.1% more than unrepaired.

| | Quantity | Prediction |
|---|---|---|
| R1 | A, one stack, period from extracted wires, slow | 6.20 to 6.35 ns, set by the cell |
| R2 | A, typical | 1.95 ns, the macro's own cycle; the logic under it |
| R3 | A, cells and macros | 1 to 2.5% over the unrepaired 788,081 um2 |
| R4 | Violations left at slow and typical | route 0, hold 0, load and slew 0 to 10 on nets whose detailed route is longer than the global one |
| R5 | A, 130 um wider at the same area | period within 1.5% of R1, wire within 3%, either way |
| R6 | C, facing macros, 130 um wider as D | 6.2 to 6.4 ns slow; 2.3 to 2.7 ns typical, set by the SRAM read |

At `WIDER=130` A's block is 498 um wide and its four macros still stand one across; D's stand two across. `facing` is for two banks: A has one, so there is no multiplexer to put in the gap, and A stays `stacked`.

### The second and last round, fixed before A's result was known (26 December 2026)

D through the common flow kept 15 capacitance misses, at most 5.2% over, and 65 missed holds at the fast library, 32 ps at worst: extracted loads came out up to 1.40 times the router's estimate. So A and D both run once more with `MARGIN=30 HOLD_MARGIN=0.04`, A as one stack at its first width. Nothing else changes and there is no third round.

| | Quantity | Prediction |
|---|---|---|
| R7 | A at `MARGIN=20`, hold at the fast library | 20 to 80 misses, under 40 ps, for D's reason |
| R8 | A at 30 and 0.04, cells and macros | 5 to 9% over the unrepaired: a hold buffer on most of the 25,000 register-to-register paths of the two skews and the cells |
| R9 | The same, period, slow | 6.2 to 6.45 ns |
| R10 | The same, left over | route 0, hold 0 at all three libraries, 0 to 3 loads |

**Changed before the second round was started, and before any result of the first:** `HOLD_MARGIN` stays at 0.005 and only `MARGIN` goes to 30, for A and D alike. An earlier run of D with 30 ps of hold to spare put in 23,000 hold buffers on the activation skew, which would change the area and energy compared here in order to cure some 65 paths. Hold misses at the fast library are counted and stated instead. R8 to R10 fall away with that; in their place, for A at `MARGIN=30`:

| | Quantity | Prediction |
|---|---|---|
| R11 | Cells and macros | 1.5 to 3.5% over the unrepaired |
| R12 | Period, slow | 6.2 to 6.4 ns |
| R13 | Left over | route 0; loads and slews 0 to 3; hold 0 at slow and typical, 20 to 80 at fast |

**The final pair, chosen before either result:** A as one stack at `WIDER=130` against D with facing macros at `WIDER=130`, both at `MARGIN=30`. The wide A is the harder one for D. Known: at `MARGIN=20` the wide A has 6.30 ns slow, 2 loads over by up to 5.4%, no missed hold, 788,342 um2, 5.05 m of wire and 2.41 pJ a multiply-add at full use without glitches.

| | A, 130 um wider, `MARGIN=30` | Prediction |
|---|---|---|
| R14 | Period, slow | 6.2 to 6.35 ns |
| R15 | Loads and slews over | 0 or 1 |
| R16 | Holds missed at slow, typical, fast | 0, 0, 0 to 20 |
| R17 | Cells and macros; wire; energy | each within 1.5% of the run at 20 |
