# Is a bus from two sides of the die real? (Dec 27, 2026)

**At 7 nm on 202 mm2, yes: twice the wires are there, and the 1.23 to 1.49 times it was said to be worth stand. On 840 mm2, no: at 45 nm the second side brings 1.20 times the wires and not 2, and 1.13 on a die that can be printed; at 7 nm 1.04.**
The wires start under the HBM stack, and a stack is 12.8 mm wide. What feeds a chip is the length of edge its stacks cover, not the length of its side.

Wire counts are a routing **bound** on a grid to scale, speeds are **simulations** by this engine, delays use wires simulated before in ngspice, and the power grid is **by hand**. Nothing is laid out and no such chip exists. ASAP7 is a predictive kit.
What would have made the answer no was written first: [two_sides.md](../predictions/two_sides.md). `python repro/two_sides/wires.py`, then `run.py checks`, `run.py price`, `draw.py`: about three minutes on two workers.

![Two dies and their HBM stacks to scale, shaded by how full the vertical metals are](two_sides.svg)

## 1. Geometry

Metals 8 and 10 run up and down in NanGate45, so they cross the top and the bottom side. Half of both is 937 wires for each mm. Metals 7 and 9 run sideways, with as many. A stack's interface and controllers make a block 12.8 mm wide and 2.27 deep (29 mm2; 0.79 deep at 7 nm).
Its wires leave straight in through 12.8 mm, or sideways through the block's two ends:

$$n = 937\,(12.8 + 2 \times 2.27) = 16{,}250 \text{ a stack, whatever the die's side}$$

Two stacks give 32,500. The engine gives one 29.0 mm side 27,190, and two sides were taken as 54,380. The program finds the same as this line, to the wire.

<!-- table:wires -->

| Node, die | Stacks | Bus wires | Over the engine's one side | Mean wire, mm | Middle cut full |
|---|---|---:|---:|---:|---:|
| 45 nm, 29.0 x 29.0 mm | one side | 27,188 | 1.00 | 17.6 | 18% |
| 45 nm, 29.0 x 29.0 mm | two sides | 32,496 | 1.20 | 14.2 | 22% |
| 45 nm, 32.3 x 26.0 mm | one side | 28,717 | 0.95 | 17.2 | 17% |
| 45 nm, 32.3 x 26.0 mm | two sides | 32,496 | 1.07 | 14.0 | 19% |
| 45 nm, 26.0 x 32.3 mm | two sides | 32,496 | 1.33 | 14.5 | 24% |
| 7 nm, 202 mm2 | two sides | 44,375 | 2.00 | 5.9 | 50% |
| 7 nm, 400 mm2 | two sides | 44,908 | 1.44 | 9.6 | 36% |
| 7 nm, 840 mm2 | one side | 43,235 | 0.95 | 18.4 | 24% |
| 7 nm, 840 mm2 | two sides | 44,908 | 0.99 | 15.2 | 25% |
| 45 nm, 29.0 x 29.0 mm | two sides, metal 5 | 48,679 | 1.79 | 14.3 | 32% |
| 45 nm, 32.3 x 26.0 mm | two sides, metal 5 | 48,679 | 1.61 | 14.1 | 29% |
| 45 nm, 29.0 x 29.0 mm | two sides, each half its own stack | 29,788 | 1.10 | 8.3 | 0% |
| 7 nm, 202 mm2 | two sides, each half its own stack | 44,375 | 2.00 | 2.7 | 0% |
| 45 nm, 29.0 x 29.0 mm | four stacks | 54,375 | 2.00 | 16.8 | 36% |
| 7 nm, 840 mm2 | four stacks | 86,470 | 1.91 | 18.2 | 47% |

<!-- end -->

- **Two stacks on one side** of 29 mm cover 25.6 of it, and there the engine's count is right. On a side under 26.1 mm (a square die under 681 mm2) they do not fit, so **every smaller die with two stacks has two sides already**, and the engine's one side is too few wires for it.
- **The engine mixes two chips:** its package puts the two stacks on opposite sides and its bus crosses one.
- **Adjacent sides** give as many wires by the same line, straight in on metals 7 and 9 for the second stack. But metal 7 also carries the power grid. Not run.
- **Four stacks, two on each side, give the full factor of 2** (1.91 at 7 nm). That is twice the memory to buy.

**Does the middle of the die hold?** Yes. Let each array take half its bytes from each stack. A cut at any depth carries the bottom stack's wires for the arrays above it and the top stack's for those below. The two add up to one side's wires at every depth. At 202 mm2 the cut is 50% full, just the limit, and never more.

**Which mapping?** Stripe each expert and each dense weight over both stacks. The other way, each half of the die fed by its own stack:

| | Striped | Each half its own |
|---|---:|---:|
| Wires, 45 nm, 11 arrays | 32,500 | 29,790: the halves hold 6 and 5 arrays |
| Fuller half over the mean, 16 users, 102 experts a layer | 1 | 1.06, placed at random |
| The same with measured use, 87 experts | 1 | 1.07; 1.06 if placed by use |
| Mean wire, 45 nm, 840 mm2 | 14.2 mm | 8.3 mm |

The uneven halves are drawn at random: 400 steps in each of 40 layers, with the experts' measured shares from [expert_tokens.md](expert_tokens.md). Striping is faster by 6% to 15% while the bus binds, and costs wire energy.

## 2. Congestion: is half of the tracks still true?

- **The arrays do not use these metals.** The routed slices stop at metal 7. They fill 46% of metal 4 and 42 to 48% of metal 6 ([array_layout.md](array_layout.md), [array_layout_d.md](array_layout_d.md)). Metals 8 to 10 are free over them.
- **The router allows 75%** of a layer's tracks in this repository's chip flow, so the bus takes two thirds of what may be used.
- **Power fits in the rest, by hand.** With a quarter of the top metals each for supply and ground and pads 150 um apart, the supply falls 0.05 mV a net at 45 nm (0.17 W a mm2) and 2 mV at 7 nm (0.35 W a mm2), on top of the grid below. C4 bumps with a thick top grid would need more.
- **Repeaters.** One every 2 mm on each wire: about 230,000 at 45 nm, under 1 mm2. Each needs a place inside an array, which no slice has reserved.
- **What binds is the edge of the controller block,** where straight-in and sideways wires are both at half. One more sideways layer there helps at once: with half of metal 5, which is free if the strip beside the controllers holds only SRAM, two sides give 1.79 times (1.61 on the printed die). Not shown: controllers use metal 5 themselves.

## 3. Delay and energy

The bus runs at twice the arrays' clock: 3.01 ns at 45 nm, 2.64 at 7. Slow corner, neighbours switching against the wire: 162 ps a mm on metal 8 with size-6 repeaters, 204 on ASAP7's M9.

<!-- table:wire -->

| | Reach in one clock of the bus, mm | Longest wire, mm | Clocks | pJ a bit, mean wire |
|---|---:|---:|---:|---:|
| 45 nm, 29.0 x 29.0, one side | 16.8 | 34.8 | 3 | 1.03 |
| 45 nm, 29.0 x 29.0, two sides | 16.8 | 26.7 | 2 | 0.83 |
| 45 nm, 29.0 x 29.0, two sides, each half its own stack | 16.8 | 18.5 | 2 | 0.49 |
| 7 nm, 202, two sides | 12.5 | 11.0 | 1 | 0.17 |
| 7 nm, 840, one side | 12.5 | 36.7 | 3 | 0.53 |
| 7 nm, 840, two sides | 12.5 | 29.5 | 3 | 0.44 |

<!-- end -->

- **All of them close, with one or two registers on the way.** That is up to 6 ns more before an operation starts. It is not in the runs; a thousand operations would lose 6 us of a step of 30 ms.
- **The engine's 7.25 mm is too short on a large die.** It fits a die fed from two sides, each half by its own stack. With both stacks on one side the mean is 17.6 mm.
- **Energy.** At 45 nm the real lengths add up to 3 to 5% to a token. Two sides cost less than one (14.2 mm against 17.6). At 7 nm on 202 mm2 the mean is 5.9 mm, less than assumed.

## 4. The die that can be printed

A field of 26 x 33 mm takes a die of 26 x 32.3.

| Stacks | Wires | |
|---|---:|---|
| Both on one 32.3 mm side | 28,720 | fits: 26.1 mm of stacks |
| Both on one 26 mm side | - | misses by 0.1 mm |
| One on each 32.3 mm side | 32,500 | 1.13 times the first row |
| One on each 26 mm side | 32,500 | the same: the stack's width counts, not the side's |

So on a printed 840 mm2 die at 45 nm, put both stacks on a long side unless the last 13% matter.

## 5. The chips, priced again

16 users, decode, 4,096 tokens, tokens a second, with the wires and mean lengths above.

<!-- table:speed45 -->

| 45 nm, 840 mm2 | Model | One side | Two sides as found | Two sides as claimed | Found, claimed |
|---|---|---:|---:|---:|---:|
| 11 plain arrays | Qwen4-35B-A3B | 370.4 | 373.1 | 373.1 | 1.01, 1.01 |
| 11 plain arrays | Qwen3-8B | 314.4 | 315.1 | 315.1 | 1.00, 1.00 |
| 11 plain arrays | Muse Glimmer 30B | 125.6 | 125.6 | 125.6 | 1.00, 1.00 |
| The same, twice the ports | Qwen4-35B-A3B | 431.2 | 435.1 | 435.1 | 1.01, 1.01 |
| The same, twice the ports | Qwen3-8B | 428.2 | 428.2 | 428.2 | 1.00, 1.00 |
| The same, twice the ports | Muse Glimmer 30B | 201.0 | 201.1 | 201.1 | 1.00, 1.00 |
| 9 arrays, ports, 16 rows, twice the lanes | Qwen4-35B-A3B | 492.9 | 531.8 | 601.6 | 1.08, 1.22 |

<!-- end -->

The plain chip and the one with twice the ports load 8 rows a clock and hardly wait for the bus: 1% at most, whatever the wires. The split loses most of its gain: 1.08 and not 1.22. On the printed die it goes from 504.8 to 531.8, 1.05. With metal 5 it is back at 601.6.

<!-- table:speed7 -->

| 7 nm, die mm2 | Model, rebalanced arrays | The engine's one side | Two stacks on one side | On two sides | Over the engine's; over one real side |
|---|---|---:|---:|---:|---:|
| 202 | Qwen4-35B-A3B, 16 | 558 | do not fit | 834 | 1.49; - |
| 202 | Qwen3-8B, 23 | 602 | do not fit | 872 | 1.45; - |
| 202 | Muse Glimmer 30B, 23 | 350 | do not fit | 431 | 1.23; - |
| 400 | Qwen4-35B-A3B, 24 | 700 | do not fit | 862 | 1.23; - |
| 840 | Qwen4-35B-A3B, 32 | 875 | 854 | 871 | 1.00; 1.02 |
| 840 | Qwen3-8B, 64 | 1153 | 1109 | 1145 | 0.99; 1.03 |

<!-- end -->

## What it means

1. **Quote the second side at 7 nm on small dies only.** The 1.31 to 1.61 on 840 mm2 of [split_by_node.md](split_by_node.md) and the 1.22 of [die_size.md](die_size.md) need four stacks, or another sideways layer.
2. **Small dies are better fed than the engine says.** Two stacks feed a 45 nm die of 400 mm2 with 32,500 wires, where the engine counts 18,750. The rebalanced chip of [die_size.md](die_size.md), priced again so, starts to wait for its edge near 590 mm2 and not at 331 to 355.
3. **In the engine since the same day, when asked** (`accuracy.bus_edge: stacks`, [edge_wires.md](edge_wires.md)): bus wires from the width of the stacks and the ends of their controllers, up to the side they stand on, for each side that has one. The wire's length is still the chip file's.

## Where it turns round

- **Wider or more stacks**, or an interface spread along the edge: every mm of edge they cover brings 937 wires at 45 nm and 1,562 at 7.
- **A die narrower than 17.3 mm at 45 nm, or 14.4 at 7:** the stack covers the side and the factor is 2.
- **A faster bus.** At 3 times the arrays' clock each wire carries half as much again; that needs no second side (1.19 to 1.43 times at 7 nm).

## Against the predictions

| | Predicted | Found |
|---|---|---|
| 1. Two stacks on one 29 mm side | 0.92 to 1.02 of the engine's count | 1.00 |
| 2. Two sides, 45 nm, 840 mm2; with metal 5 | 1.05 to 1.25; 1.3 to 1.7 | 1.20; **1.79, miss** |
| 3. 7 nm, 202 mm2 | 1.85 to 2.0 | 2.00 |
| 4. 7 nm, 840 mm2 | 1.1 to 1.4 | **1.04, miss**: the controllers are shallow, so little leaves sideways |
| 5. Striped against each half its own | within 5%; twice the length | **9%, miss**, from 6 and 5 arrays; 1.7 times |
| 6. Uneven halves; measured use | 6%; 8 to 15% | 6%; **7%, miss** |
| 7. Longest wire at 45 nm; mean on one side | one more register; 14 mm | one, or two from one side; **17.6 mm, miss** |
| 8. Which sides of the printed die | within 5% | the same |
| 9. Plain and ports chips | 1.00 to 1.05 | 1.00 to 1.01 |
| 10. The split, 45 nm | 1.02 to 1.12 | 1.08 |
| 11. Qwen4-35B-A3B, 7 nm, 202 mm2 | 1.40 to 1.49 | 1.49 |

Of the five ways to a no, two hold on 840 mm2. **Tracks:** 1.195 at 45 nm and 1.04 at 7 nm, under the 1.2 I had set. **Speed:** the plain and ports chips and both 7 nm chips gain under 5%; only the split gains more, 1.08. The middle, the balance and the time of the wires refute nothing, and on 202 mm2 none of the five holds.

## Not shown

- A layout. The program knows tracks and distances; it does not know vias, detours round macros or crosstalk between bus wires on the way sideways.
- The interface's 8 mm2 a stack is this repository's own floorplan figure, at both nodes. Twice the depth would add 4,250 wires a stack at 45 nm.
- Both kinds of array were given equal parts of the bus. An operation that uses only some arrays uses only their wires.
- Heat at the edge, and other than 16 users.
