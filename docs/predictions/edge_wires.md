# The bus counted from the stacks: predictions (Dec 27, 2026, before the engine was changed)

The mend of "wires at the die's edge" in [ERRORS.md](../ERRORS.md). Nothing below had been run with the new count when this was written. Known before: the routing bound of [two_sides.md](../results/two_sides.md) and the chips it priced from outside the engine, and the runs of [die_size.md](../results/die_size.md) with twice the wires.

**The new count, by hand.** On a side that carries $k$ stacks, wires start along

$$\min\left(S,\ 12.8\,k + 0.5\,(k-1) + 2d\right)\ \text{mm}, \qquad d = \frac{8 + \text{controllers of one stack, mm}^2}{12.8}$$

$d$ is 2.24 mm at 45 nm and 0.79 at 7 nm. Half of the tracks: 937 wires a mm at 45 nm, 1,562 at 7 nm. Two stacks stand on one side from 26.1 mm on, else on two.

| Die | Stacks stand on | Wires now | New count |
|---|---|---:|---:|
| 45 nm, 840, square | one side | 27,170 | 27,170 |
| 45 nm, 840, 32.3 wide x 26.0 | one | - | 28,700 |
| 45 nm, 840, 26.0 wide x 32.3 | two | - | 32,400 |
| 45 nm, 720, square | one | 25,150 | 25,150 |
| 45 nm, 600 | two | 22,960 | 32,400 |
| 45 nm, 400 | two | 18,750 | 32,400 |
| 45 nm, 210 | two, the whole of both | 13,580 | 27,170 |
| 7 nm, shrunk to 201.6 | two | 45,280 (of the 840 mm2 die) | 44,370 |
| 7 nm, 840, square | one | 45,280 | 43,230 |
| One stack, 45 nm, 840 | one | 27,170 | 16,200 |

## Published chips, decode, 16 users: Qwen4-35B-A3B, then Qwen3-8B

| | Now | Predicted change with the new count |
|---|---:|---|
| nw45_vlsr_realistic | 305.6, 261.0 | none, to the last digit |
| nw45_vlsr_realistic_128 | - | none |
| nw45_vlsr2 | 435.3, 378.1 | none |
| nw7_vlsr_realistic | 346.8, 296.9 | 0 to -0.5%, 0 to -0.3% |
| the same, only the outline corrected (one whole side of 14.2 mm) | | -1 to -6%, 0 to -2% |
| chips without `bus_cross_section` (nw45_vlsr, nw45_final, nw7, nw5_*) | | none: they hold the bus to no edge at all, which stays an ideal |

So nothing published should move by 1%. Chips with one stack on 840 mm2 lose 40% of their wires, and small dies gain up to twice.

**A die that can be printed,** in place of the square: nw45_vlsr_realistic 0 to +0.5% either way up; nw45_vlsr2 0 to +2%.

## die_size.md, rebalanced chip, Qwen4-35B-A3B, tokens/s

| mm2 | Now | Predicted |
|---:|---:|---:|
| 210 | 79.9 | 79 to 81 |
| 300 | 158.0 | 158 to 160 |
| 400 | 274.2 | 280 to 284 |
| 500 | 340.2 | 355 to 375 |
| 600 | 383.1 | 410 to 430 |
| 720 | 437.8 | 437.8; 26.0 wide and so on two sides, 465 to 485 |
| 840 | 492.9 | 492.9; 26.0 wide 531 (priced before from outside) |

- The plain chip moves by at most 1% at every size. Qwen3-8B with two stacks by at most 1.5% up; with one stack by at most 2% down, so its best chip of each size stays within 1%.
- No expert of the rebalanced chip waits for the edge up to 500 mm2, some or all do at 600, all at 720 and 840 as squares.
- Best size for each mm2: still 400 to 500. **A square of 720 gets fewer wires than one of 600**, since its stacks just fit one side. That is the square's fault: at 26.0 wide it has them all.

## split_by_node.md, 7 nm, tokens/s

| | Now | Predicted |
|---|---:|---:|
| 202 mm2, all three models | the page's rows with two sides | the same within 0.5% |
| 400 mm2, Qwen4-35B-A3B: plain, rebalanced | 645, 700 | 720 to 790, 855 to 870 |
| 400 mm2, Qwen3-8B | 735, 857 | 820 to 900, 1,020 to 1,120 |
| 400 mm2, Muse Glimmer | 417, 473 | 418 to 435, 530 to 565 |
| 840 mm2, all | | -1 to -4% where the bus is the largest wait |
