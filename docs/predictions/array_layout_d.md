# Prediction: does split D's array route?

Written on 27 December 2026 (UTC), before any synthesis or placement of this shape. Nothing below is a result. Results and misses go to `docs/results/array_layout_d.md`.

D is 64 rows with BOTH twice the sum ports (two macros for two columns) and 16 weight rows loaded a clock. Already seen: A (one port, 8 rows) routes at 6.32 ns slow; C (two ports, 8 rows) is 316 tracks over at the foot of the macro nearest the mesh.

## Floorplans

- **facing**: the two macros of a column pair stand pin edge to pin edge, one of them flipped, and the 64 read multiplexers are fixed in the gap between them. A pair then sends out one bundle of 64 read lanes, as in A. Channel 60 um wider than C's.
- **flat**: facing, and the block 130 um wider and lower at the same area, so that macros stand two across. Cells are wider than tall, so each column also has more vertical tracks for the weight bus.
- **sides**: half of the column pairs have their macros under the mesh, half above it. The weights enter from the top edge, past the upper macros.

## By hand, before any run

A column at 60% cell use is about 40 um wide: 142 tracks on metal 4, 142 on metal 6. It carries 128 weight wires, 32 of return and 32 of sums: 192 of 284, or 68%, before metal 2.
Over a macro only metal 6 is free.

| | Quantity | Prediction |
|---|---|---|
| D1 | facing, 60% | routes (zero overflow in global routing) |
| D2 | flat, 60% | routes, with less metal 4 and 6 in use than facing |
| D3 | sides, 60% | fails, at the upper macros: 1,024 weight wires at 8 columns must pass 206 um of macro on metal 6 alone or squeeze through the channel |
| D4 | Period before routing, slow | 6.2 to 6.4 ns for all three; the multiply-add sets it |
| D5 | Cell area against A, macros apart, 8 columns | +4 to 8%: the loader's lane skew grows from 28 to 120 bytes a column |
| D6 | Weight bus wire a multiplier | twice A's, 4.6 mm |

What would sink D: facing and flat both over their tracks at 60% and at 50% cell use.

### Added at 00:22 UTC, after the first run and before the others

Seen: facing at 4 columns, 60%, has zero overflow, metal 4 at 44% and metal 6 at 45%, and 6.24 ns before routing. A slice of 4 columns also serves as a control: the same netlist in the old floorplan (all macros one way up, multiplexers where the placer puts them).

| | Quantity | Prediction |
|---|---|---|
| D7 | The old floorplan, D at 4 columns, 60% | over its tracks, at the foot of the macro nearest the mesh |
| D8 | sides at 4 columns | over its tracks at the upper macros; less than at 8 columns |
| D9 | facing at 4 columns, detailed routing | under 20 violations at the end, 6.2 to 6.5 ns slow with extracted wires |
