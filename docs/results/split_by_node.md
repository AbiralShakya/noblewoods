# Does the split change at 7 and at 5 nm? (Dec 27, 2026)

**ASAP7 and ASAP5 are open predictive kits, not a foundry's process, and no such chip exists.** Speeds are simulations by this repository's engine, areas and delays of single blocks are synthesis without wires between cells, and hand estimates are marked.

ANSWER

Decode, 16 users, 4,096 tokens, INT8 weights, two HBM4 stacks everywhere. Predictions, written first: [split_by_node.md](../predictions/split_by_node.md).
`python repro/split_by_node/run.py tables` makes the tables from the stored runs; `sweep` runs them again, about 25 minutes on two workers, and resumes.

## The table

"Plain" is more arrays of 64x64 as published, each with its 32 sum ports, an 8-row loader and 16 lanes. "Rebalanced" has 64 ports, 16 rows and 32 lanes for each array (40 at 45 nm). Each is the fastest count tried that fits.

<!-- table:nodes -->
<!-- end -->

What to spend on:

SPENDON

## Why: the equation

Clocks an array spends on one 64 x 64 tile of weights, with $A$ arrays, $r$ rows loaded a clock, $p$ sum ports of 8 bytes and $M$ tokens sharing the tile:

$$t = \max\left(M,\ \frac{64}{r},\ \frac{64\,M}{p},\ \frac{4096\,A}{B_{bus}},\ \frac{4096\,A}{B_{HBM}}\right)$$

The first three terms are what the split of [fixed_area.md](fixed_area.md) buys. The last two grow with the number of arrays, and no logic makes them smaller. At 45 nm eight or ten arrays fill 840 mm2 and the first three bind. At 7 nm an array with its lanes
takes 6.7 mm2 and not 73, so a chip runs into the bus.

The bus is half the tracks of one die side at a 0.32 um pitch. It is short of HBM's 2.78 TB/s on every die here: 0.84 TB/s at 202 mm2, 1.18 at 400 and 1.71 at 840.

| Bus takes over at, by hand | 202 mm2 | 400 mm2 | 840 mm2 | HBM would, any die |
|---|---:|---:|---:|---:|
| Experts, one or two tokens a tile: plain, rebalanced | 9, 4 | 12, 6 | 18, 9 | 29, 14 |
| Dense, 16 tokens a tile: plain, rebalanced | 35, 17 | 49, 24 | 71, 35 | 115, 57 |

Whole models, simulated:

<!-- table:takeover -->
<!-- end -->

A model lies between or above the two rows by hand because its attention, recurrent state and dense products wait for other things.

## 7 nm: plain against rebalanced on the same die

<!-- table:best -->
<!-- end -->

Past the best count a chip gets slower, not only no faster: 120 plain arrays give 538 tokens/s on Qwen4-35B-A3B where 32 give 781. The engine gives every array a part of each operation, and parts that small are padded and moved more often. A real chip would leave arrays idle.

## 7 nm: what the spare area is worth

Times as fast as the best rebalanced chip on that die. Columns are the model and the die in mm2.

<!-- table:spend -->
<!-- end -->

SPENDTEXT

## 5 nm: is the engine's scaling right?

**ASAP5 has no cell library.** Its release (version 0.4, BSD 3-clause) is transistor models, design rules, two SRAM bit cells and the layouts of four logic cells: inverter, NAND2, NOR2, flip-flop. There is nothing for a synthesis tool to read. So the same INT8 and BF16
multiply-adds, with 8 x 8 bit BF16 significands, were mapped to those four kinds of cell in all three processes. ASAP5's cell areas are read off its layouts. Its delays are simulated in ngspice from its transistor models, on a bench that also ran on ASAP7.

Fractions of the older node:

<!-- table:synth -->
<!-- end -->

SYNTHTEXT

## SRAM shrinks less than logic

| | Logic | SRAM | mm2 a MiB | MiB for the area of one plain array and its lanes |
|---|---:|---:|---:|---:|
| 45 nm | 1 | 1 | 12.25 | 6 |
| 7 nm (routed ASAP7 blocks, ASAP7's bank) | 0.099 | 0.026 | 0.32 | 21 |
| 5 nm (ASAP5 synthesis, published bit cells) | 0.036 | 0.020 | 0.25 | 10 |

Bit cells: 0.027 um2 at 7 nm ([Wu et al., IEDM 2016](https://ieeexplore.ieee.org/document/7838333)) and 0.021 at 5 nm ([Yeap et al., IEDM 2019](https://ieeexplore.ieee.org/abstract/document/8993577/)), a factor of 0.78 where logic has 0.37. ASAP5's own cell is 0.208 x 0.088 um, 0.018 um2.
From 7 to 5 nm an array costs half as much SRAM as before. MEMORYTEXT
The step from 45 to 7 nm flatters SRAM: it compares OpenRAM's macro, which is loosely packed, with ASAP7's bank.

## Two things found in the engine

1. **A shrunk die keeps the bus of the die before it shrank.** `vlsr/fabric.py` sizes the bus on the 840 mm2 outline (line 1671) and shrinks the die afterwards (line 2761), so `nw7_vlsr_realistic` has 45,280 wires where its 14.2 mm side has room for 22,180. Its published 346.8 tokens/s stand,
because eight arrays do not need them; every larger 7 or 5 nm chip is too fast. These runs give the bus the die it is on. Proposed: call `_node_die_area` before the route is sized.
2. **The wire plane is held to 45 nm's 0.8 um pitch while the die edge uses 0.32.** With the first corrected, this alone would leave the 202 mm2 die 0.66 TB/s and not 0.84. Proposed: one pitch for both.

`repro/split_by_node/run.py` makes both corrections from outside; nothing under `vlsr/` was changed.

A trap avoided: the engine lets an array use the ports of one SRAM region, so with more arrays than regions several starve. Here every array has its own region. The eight-region layout was run as well for the best chips.

## Where it turns round

TURNS

## Against the predictions

PREDICTIONS

## Not shown

- No wires between cells, no clock tree, no placement: a real 5 nm block gains less than the synthesized one, since wires get slower as they get thinner.
- One free number was fitted at 5 nm: the drawn channel length at which ASAP5's transistor gives the currents of its own paper (43.8 and 35.4 uA a fin against 42.9 and 37.2). Its cards are for version 107 of the transistor model and ran in version 110.
- SRAM periods stay at 45 nm's scaling in the engine at every node.
- BF16 arrays are drawn about twice too large in the engine at every node. At their real size more plain arrays would fit on the 202 mm2 die.
- Two sides of bus wires are a count of tracks, not a floorplan.
