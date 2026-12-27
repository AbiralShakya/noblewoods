# Is a bus from two sides of the die real? What would refute it, and predictions (Dec 27, 2026, before the runs)

Claimed so far: twice the wires, 1.20 to 1.61 times as fast at 7 nm, 1.22 at 45 nm on 840 mm2. Both took "half of metals 8 and 10 along one side" and doubled it.

## The answer is no, for a chip, if any of these holds

1. **Tracks.** With at most half of any layer's tracks at any place, two stacks on two sides bring in less than 1.2 times what two stacks on one side do.
2. **The middle.** Arrays that need weights from both stacks ask for more than half the tracks at some cut inside the die.
3. **Balance.** If each half of the die eats from its own stack only, uneven halves cost more than the wires gain.
4. **Time.** The longest wire does not close at the bus's clock even with registers on the way, or its energy adds more than 5% to a token.
5. **Speed.** With the wires found here, the chip gains less than 5%.

## By hand, before the program

- Metals 8 and 10 both run vertically in NanGate45. Their tracks cross the top and the bottom side. A stack on the left or right side would need metals 7 and 9, and 7 carries the power grid.
- Half of 8 and 10 is 937 wires for each mm. An HBM4 stack is 12.8 mm wide (JEDEC), so **its wires start in a window of 12.8 mm and not on a side of 29.** Straight in go 12,000. Sideways out of a controller block 1.64 mm deep go 1,540 at each end on metals 7 and 9. That is 15,100 a stack, 30,200 for two:
  1.11 times the 27,170 the engine gives one side, not 2.
- Two stacks beside each other on one 29 mm side cover 25.6 mm of it, so there the engine's count is nearly right. **The one-sided chip has both stacks on that side**; its opposite-side placement and its one-sided bus do not belong together.
- At 7 nm on 202 mm2 the die is 14.2 mm wide and the stack 12.8. Nothing has to spread. Two stacks do not fit one side at all.
- If every array takes half its bytes from each stack, a cut at depth y carries the top stack's wires for the arrays below it and the bottom stack's for those above. The two parts add up to one side's wires at every depth. So the middle is as full as the edge and no fuller.

## Predicted

| | |
|---|---|
| 1. Two stacks on one 29 mm side, over the engine's count | 0.92 to 1.02 |
| 2. One stack on each of two sides, 45 nm, 840 mm2, over two on one side | 1.05 to 1.25. With metal 5 used over the controllers and SRAM at the edge: 1.3 to 1.7 |
| 3. The same at 7 nm on 202 mm2, over the engine's one side | 1.85 to 2.0 |
| 4. At 7 nm on 840 mm2 | 1.1 to 1.4 |
| 5. Bytes from both stacks for each array, against each half on its own | same capacity within 5%, about twice the wire length |
| 6. Uneven halves, 102 experts a layer at 16 users | 6% slower; with measured routing 8 to 15% |
| 7. The longest wire, 45 nm | one more register; the mean wire is 14 mm on one side where the engine has 7.25 |
| 8. Printed die, stacks on the two 32.3 mm sides or the two 26 mm ones | within 5% of each other, since the window and not the side counts |
| 9. Plain and ports chips of fair_baseline.md with two sides | 1.00 to 1.05: with 8 rows a clock they hardly wait for the bus |
| 10. The 45 nm split of 16 rows, 840 mm2 | 1.02 to 1.12 and not 1.22 |
| 11. 7 nm, 202 mm2, Qwen4-35B-A3B, 16 rebalanced arrays | 1.40 to 1.49: stands |
