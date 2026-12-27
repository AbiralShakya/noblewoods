# Does the split change at 7 and at 5 nm? (Dec 27, 2026)

**ASAP7 and ASAP5 are open predictive kits, not a foundry's process, and no such chip exists.** Speeds are simulations by this repository's engine, areas and delays of single blocks are synthesis without wires between cells, and hand estimates are marked.

**Yes, by the size of the die. At 45 nm the split decides. At 7 and 5 nm two memory stacks bring in the same wires whatever the die, and a large die waits for them.** On the same die the rebalanced chip is 1.33 to 1.36 times a plain one at 45 nm. At 7 nm it is 1.13 to 1.45 times on 202 mm2, 1.11 to 1.20 on 400 and 1.06 to 1.12 on 840; at 5 nm 1.10 to 1.14.
**The large die buys little:** four times the silicon gives 1.02 times the speed on Qwen4-35B-A3B, 1.31 on Qwen3-8B and 1.36 on Muse Glimmer, each at its best at 7 nm. More stacks, or a faster bus, come before more area.

**Corrected the same day.** The first run counted the bus along one whole side of the die. A stack's wires start under its 12.8 mm, and two stacks stand on two sides of a small die. The tables marked "now" are priced again with the engine's own count, `accuracy.bus_edge: stacks` ([edge_wires.md](edge_wires.md)): twice the wires on 202 mm2, 1.44 times on 400 and 0.99 on 840. The first run had the split at 1.09 to 1.25 on 202 mm2, on half the wires.
Two tables further down are still the first run's: they ask what more wires than two stacks bring in would be worth.

Decode, 16 users, 4,096 tokens, INT8 weights, two HBM4 stacks everywhere. Predictions, written first: [split_by_node.md](../predictions/split_by_node.md).
`python repro/split_by_node/run.py tables` makes the tables from the stored runs. `python repro/edge_wires/run.py nodes` runs the tables marked "now" again and `repro/split_by_node/run.py sweep` the others; both resume.

## The table, now

"Plain" is more arrays of 64x64 as published, each with its 32 sum ports, an 8-row loader and 16 lanes. "Rebalanced" has 64 ports, 16 rows and 32 lanes for each array (40 at 45 nm). Each is the fastest count tried that fits. The 840 mm2 die at 7 nm is 26.0 x 32.3 mm, with a stack on each of two sides; at 5 nm its rows are the first run's, with 1% more wires.

<!-- table:nodes -->

| Model | Node, die mm2 | Best plain: arrays, tokens/s, mm2 used | Best rebalanced | Ratio | Plain waits for | Rebalanced waits for |
|---|---|---:|---:|---:|---|---|
| Qwen4-35B-A3B | 45 nm, 840 | 10, 370, 790 | 8, 492, 780 | 1.33 | loading and multiplying 44%, sums at the local SRAM 35% | the bus 47%, loading and multiplying 28% |
| Qwen4-35B-A3B | 7 nm, 202 | 28, 757, 200 | 23, 858, 194 | 1.13 | the bus 41%, sums at the local SRAM 24% | the bus 53%, loading and multiplying 26% |
| Qwen4-35B-A3B | 5 nm, 202 | 32, 1177, 87 | 32, 1343, 101 | 1.14 | the bus 38%, sums at the local SRAM 26% | the bus 46%, vector lanes 18% |
| Qwen4-35B-A3B | 7 nm, 840 | 32, 778, 227 | 32, 871, 266 | 1.12 | the bus 42%, vector lanes 24% | the bus 53%, loading and multiplying 20% |
| Qwen4-35B-A3B | 5 nm, 840 | 32, 1187, 87 | 32, 1357, 101 | 1.14 | the bus 38%, sums at the local SRAM 26% | the bus 46%, vector lanes 19% |
| Qwen3-8B | 45 nm, 840 | 10, 298, 790 | 8, 396, 780 | 1.33 | sums at the local SRAM 74%, shared SRAM 24% | loading and multiplying 99%, vector lanes 1% |
| Qwen3-8B | 7 nm, 202 | 28, 710, 200 | 23, 872, 194 | 1.23 | sums at the local SRAM 99%, vector lanes 1% | loading and multiplying 51%, the bus 48% |
| Qwen3-8B | 5 nm, 202 | 64, 1503, 167 | 64, 1693, 196 | 1.13 | the bus 53%, sums at the local SRAM 44% | the bus 96%, shared SRAM 3% |
| Qwen3-8B | 7 nm, 840 | 64, 1066, 443 | 64, 1145, 520 | 1.07 | the bus 54%, sums at the local SRAM 43% | the bus 95%, shared SRAM 3% |
| Qwen3-8B | 5 nm, 840 | 64, 1517, 167 | 64, 1722, 196 | 1.13 | the bus 52%, sums at the local SRAM 44% | the bus 96%, shared SRAM 3% |
| Muse Glimmer 30B | 45 nm, 840 | 10, 118, 790 | 8, 160, 780 | 1.36 | sums at the local SRAM 70%, shared SRAM 27% | loading and multiplying 94%, sums at the local SRAM 5% |
| Muse Glimmer 30B | 7 nm, 202 | 28, 296, 200 | 23, 431, 194 | 1.45 | sums at the local SRAM 96%, vector lanes 2% | loading and multiplying 80%, sums at the local SRAM 18% |
| Muse Glimmer 30B | 5 nm, 202 | 64, 777, 167 | 64, 857, 196 | 1.10 | sums at the local SRAM 61%, the bus 37% | the bus 97%, vector lanes 2% |
| Muse Glimmer 30B | 7 nm, 840 | 64, 554, 443 | 64, 585, 520 | 1.06 | sums at the local SRAM 56%, the bus 41% | the bus 97%, vector lanes 2% |
| Muse Glimmer 30B | 5 nm, 840 | 64, 783, 167 | 64, 876, 196 | 1.12 | sums at the local SRAM 61%, the bus 35% | the bus 97%, vector lanes 2% |

<!-- end -->

What to spend on:

| | What binds | Spend area on |
|---|---|---|
| 45 nm, 840 mm2 | The array's own three terms: loading for experts, sums for dense products | Sum ports, the loader and lanes, as in [fixed_area.md](fixed_area.md). Not more arrays |
| 7 nm | The bus, from 12 to 48 rebalanced arrays on, by model and die. On 202 mm2 the two dense models run out of area first | First 23 to 32 rebalanced arrays, 194 to 266 mm2 (up to 64 for a dense model on 840, for 6% more). Then wires, not area: more stacks, or a faster bus. SRAM last |
| 5 nm | The same bus: 32 arrays take 101 mm2 | The same, on the smallest die that holds the stacks: 840 mm2 gives 1.01 to 1.02 times what 202 does |

## Why: the equation

Clocks an array spends on one 64 x 64 tile of weights, with $A$ arrays, $r$ rows loaded a clock, $p$ sum ports of 8 bytes and $M$ tokens sharing the tile:

$$t = \max\left(M,\ \frac{64}{r},\ \frac{64\,M}{p},\ \frac{4096\,A}{B_{bus}},\ \frac{4096\,A}{B_{HBM}}\right)$$

The first three terms are what the split of [fixed_area.md](fixed_area.md) buys. The last two grow with the number of arrays, and no logic makes them smaller. At 45 nm eight or ten arrays fill 840 mm2 and the first three bind. At 7 nm an array with its lanes
takes 6.7 mm2 and not 71, so a chip runs into the bus.

The bus is half the tracks, at a 0.32 um pitch, of the edge its stacks cover: two times 14.2 to 14.4 mm. That is 1.68 to 1.70 TB/s **on every die here**, short of HBM's 2.78.

| By hand | The bus takes over at | HBM would |
|---|---:|---:|
| Experts, one or two tokens a tile: plain, rebalanced | 18, 9 | 29, 14 |
| Dense, 16 tokens a tile: plain, rebalanced | 70, 35 | 115, 57 |

Whole models, simulated, now:

<!-- table:takeover -->

| First count tried at which the bus is the largest wait | 202 mm2 | 400 mm2 | 840 mm2 |
|---|---:|---:|---:|
| Qwen4-35B-A3B, plain | 20 | 24 | 32 |
| Qwen4-35B-A3B, rebalanced | 12 | 12 | 16 |
| Qwen3-8B, plain | never | 40 | 48 |
| Qwen3-8B, rebalanced | never | 24 | 32 |
| Muse Glimmer 30B, plain | never | never | 96 |
| Muse Glimmer 30B, rebalanced | never | 48 | 48 |

<!-- end -->

The dies differ by their shared parts only in what fits: a full 202 mm2 holds 28 plain or 23 rebalanced arrays. A model lies between or above the two rows by hand because its attention, recurrent state and dense products wait for other things.

## 7 nm: plain against rebalanced on the same die, now

<!-- table:best -->

| Model | Die, mm2 | Best plain: arrays, tokens/s, mm2 used | Best rebalanced | Ratio | The rebalanced one waits for |
|---|---:|---:|---:|---:|---|
| Qwen4-35B-A3B | 202 | 28, 757, 200 | 23, 858, 194 | 1.13 | the bus 53%, loading and multiplying 26% |
| Qwen4-35B-A3B | 400 | 40, 784, 281 | 32, 871, 266 | 1.11 | the bus 53%, loading and multiplying 20% |
| Qwen4-35B-A3B | 840 | 32, 778, 227 | 32, 871, 266 | 1.12 | the bus 53%, loading and multiplying 20% |
| Qwen3-8B | 202 | 28, 710, 200 | 23, 872, 194 | 1.23 | loading and multiplying 51%, the bus 48% |
| Qwen3-8B | 400 | 48, 899, 335 | 32, 1080, 266 | 1.20 | the bus 52%, loading and multiplying 47% |
| Qwen3-8B | 840 | 64, 1066, 443 | 64, 1145, 520 | 1.07 | the bus 95%, shared SRAM 3% |
| Muse Glimmer 30B | 202 | 28, 296, 200 | 23, 431, 194 | 1.45 | loading and multiplying 80%, sums at the local SRAM 18% |
| Muse Glimmer 30B | 400 | 56, 493, 389 | 48, 570, 393 | 1.16 | the bus 82%, sums at the local SRAM 12% |
| Muse Glimmer 30B | 840 | 64, 554, 443 | 64, 585, 520 | 1.06 | the bus 97%, vector lanes 2% |

<!-- end -->

Past the best count a chip gets slower, not only no faster: 120 plain arrays give 535 tokens/s on Qwen4-35B-A3B where 32 give 778. The engine gives every array a part of each operation, and parts that small are padded and moved more often. A real chip would leave arrays idle.

## 7 nm: what the spare area is worth

**The first run, over one whole side of wires.** On 202 mm2 "two sides" is what two stacks bring in, and so is already in the tables above. On 400 and 840 mm2 it takes more: four stacks at 840. Times as fast as the best rebalanced chip on that die with one side. Columns are the model and the die in mm2.

<!-- table:spend -->

| Added to the best rebalanced chip | Qwen4-35B-A3B, 202 | Qwen4-35B-A3B, 400 | Qwen4-35B-A3B, 840 | Qwen3-8B, 202 | Qwen3-8B, 400 | Qwen3-8B, 840 | Muse, 202 | Muse, 400 | Muse, 840 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bus at 3 times the arrays' clock | 1.29 | 1.26 | 1.27 | 1.29 | 1.28 | 1.43 | 1.20 | 1.19 | 1.42 |
| Bus from two sides | 1.49 | 1.45 | 1.31 | 1.45 | 1.44 | 1.52 | 1.23 | 1.20 | 1.61 |
| Both | 1.82 | 1.60 | 1.31 | 1.67 | 1.52 | 1.52 | 1.24 | 1.20 | 1.61 |
| The rest of the die as SRAM, 512 ports | 1.00 (207 MiB) | 0.98 (616 MiB) | 0.94 (1756 MiB) | - | 0.99 (423 MiB) | 0.96 (985 MiB) | - | 1.00 (423 MiB) | 1.00 (985 MiB) |
| The same, 4,096 ports | 1.01 | 1.03 | 1.10 | - | 1.01 | 1.05 | - | 1.01 | 1.05 |
| State and caches in HBM | 1.03 | 1.03 | 1.02 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Eight SRAM regions | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.01 | 1.00 | 1.00 |

<!-- end -->

- **Wires win.** The bus from two sides needs no area to speak of (its repeaters are under 0.1 mm2) and helps every model on every die. The 202 mm2 die with its two stacks gives 858 tokens/s on Qwen4-35B-A3B, an 840 mm2 die with two stacks 871.
- **HBM takes over at 840 mm2** once the bus has two sides (3.4 against 2.8 TB/s), and at 400 mm2 once it is also clocked faster. "Both" adds nothing to two sides at 840 mm2 for that reason. Muse Glimmer then waits for multiplying.
- **SRAM needs ports, and then gives 1.01 to 1.10.** With the 512 ports of the published chip it makes the chip slower, since the state waits there. With 4,096, 554 mm2 of SRAM hold all of Qwen4-35B-A3B's recurrent state (1 GB) and give 1.10. The experts, which are most of the traffic, need 30 GiB, some 9,800 mm2.
- State and caches kept out of the shared SRAM gain 2 to 3% on the hybrid model, for plain and rebalanced chips alike. The tables above do not include it at 7 and 5 nm.

**With twice the wires of a whole side, does the split pay again?** The first run once more: the 202 mm2 column is the real chip, the others need more stacks.

<!-- table:wide -->

| Rebalanced over plain | 202 mm2 | 400 mm2 | 840 mm2 |
|---|---:|---:|---:|
| Qwen4-35B-A3B, one side of wires | 1.09 (514, 558) | 1.09 (645, 700) | 1.12 (781, 875) |
| Qwen4-35B-A3B, two sides | 1.12 (757, 851) | 1.15 (899, 1031) | 1.16 (985, 1146) |
| Qwen3-8B, one side of wires | 1.12 (536, 602) | 1.17 (735, 857) | 1.08 (1071, 1153) |
| Qwen3-8B, two sides | 1.23 (710, 872) | 1.27 (1022, 1300) | 1.30 (1353, 1755) |
| Muse Glimmer 30B, one side of wires | 1.25 (279, 350) | 1.13 (417, 473) | 1.06 (556, 590) |
| Muse Glimmer 30B, two sides | 1.45 (296, 431) | 1.35 (511, 689) | 1.38 (684, 947) |

<!-- end -->

The answer is yes. The split is a way to use data that arrives; while the bus is the limit there is nothing for it to use. In brackets: tokens a second, plain and rebalanced, each the faster of its best count with one side and the next one up.

## 5 nm: is the engine's scaling right?

**ASAP5 has no cell library.** Its release (version 0.4, BSD 3-clause) is transistor models, design rules, two SRAM bit cells and the layouts of four logic cells: inverter, NAND2, NOR2, flip-flop. There is nothing for a synthesis tool to read. So the same INT8 and BF16
multiply-adds, with 8 x 8 bit BF16 significands, were mapped to those four kinds of cell in all three processes. ASAP5's cell areas are read off its layouts. Its delays are simulated in ngspice from its transistor models, on a bench that also ran on ASAP7.

Fractions of the older node:

<!-- table:synth -->

| Step, the same four cells unless said | INT8 area | BF16 area | INT8 delay | BF16 delay |
|---|---:|---:|---:|---:|
| 45 to 7 nm, whole libraries | 0.072 | 0.085 | 0.690 | 0.844 |
| 45 to 7 nm | 0.073 | 0.073 | 0.878 | 0.874 |
| 7 to 5 nm, no wires inside the cells | 0.364 | 0.368 | 0.350 | 0.348 |
| 7 to 5 nm, wires inside the cells estimated | 0.373 | 0.377 | 0.431 | 0.458 |
| *Check: ASAP7 as simulated over ASAP7 as published* | 1.005 | 1.004 | 1.022 | 1.049 |

<!-- end -->

**Area.** 7 to 5 nm is 0.36 to 0.38 in these kits where the engine has 0.54, a density gain of 2.7 and not the 1.84 a foundry publishes. The gate pitch and cell height give 0.51 of it; the rest is that ASAP5's cells are fewer gate pitches wide (a NAND2 3 and not 4, a flip-flop 13 and not 20).
ASAP7 is a loosely drawn kit, so this does not show that the foundry's number is wrong.

| Logic area over 45 nm | Engine | Synthesis here |
|---|---:|---:|
| 7 nm by rule; from routed blocks | 0.055; 0.099 | 0.072 to 0.085 |
| 5 nm by rule, the default | 0.030 | 0.027 to 0.028 |
| 5 nm by `node_chain`, from the routed 7 nm blocks | 0.054 | 0.036 (0.099 x 0.37) |

The default is close at 5 nm because two errors cancel: its step to 7 nm is too large a gain and its step from 7 to 5 too small. `node_chain` is about 1.5 times too large by these kits.

**Delay.** The engine keeps the 45 nm clock at 5 nm. Synthesis gives ASAP5 0.43 to 0.46 of ASAP7's delay, and about 0.4 of NanGate45's, so by these kits the engine's 5 nm clock is about 2.4 times too slow. That is an upper end. TSMC states 15% more speed for the same step. The kit's gain is nearly all smaller pins: 0.10 fF against
0.33 for an inverter, before the wires. At 7 nm the engine's clock ratio of 0.85 to 0.88 agrees with synthesis (0.69 to 0.88).

**In the chips above** 5 nm has 0.37 of ASAP7's logic area and 0.67 of its period, 3.54 ns. The 0.67 is an assumption, not a result: slower than synthesis to leave room for wires, faster than the foundry's 15%.

`repro/split_by_node/cells.py` makes the four-cell libraries and `synth.py` maps and times the blocks (`mac.v`, checked against exact arithmetic on 20,000 cases). They need the two kits, ngspice, yosys and a compiled BSIM-CMG 110; none is in this repository. ASAP5 commit 97962f34.

## SRAM shrinks less than logic

| | Logic | SRAM | mm2 a MiB | MiB for the area of one plain array and its lanes |
|---|---:|---:|---:|---:|
| 45 nm | 1 | 1 | 12.25 | 6 |
| 7 nm (routed ASAP7 blocks, ASAP7's bank) | 0.099 | 0.026 | 0.32 | 21 |
| 5 nm (ASAP5 synthesis, published bit cells) | 0.036 | 0.020 | 0.25 | 10 |

Bit cells: 0.027 um2 at 7 nm ([Wu et al., IEDM 2016](https://ieeexplore.ieee.org/document/7838333)) and 0.021 at 5 nm ([Yeap et al., IEDM 2019](https://ieeexplore.ieee.org/abstract/document/8993577/)), a factor of 0.78 where logic has 0.37. ASAP5's own cell is 0.208 x 0.088 um, 0.018 um2.
From 7 to 5 nm an array costs half as much SRAM as before. In the same 16-array chip SRAM goes from 4.6 to 9.4% of the silicon used. It does not change the split: neither is scarce while the bus binds.
The step from 45 to 7 nm flatters SRAM: it compares OpenRAM's macro, which is loosely packed, with ASAP7's bank.

## Two things found in the engine, mended when asked

1. **A shrunk die kept the bus of the die before it shrank:** 45,280 wires for `nw7_vlsr_realistic`, where one side of its 14.2 mm has room for 22,180 and its two stacks bring in 44,370. Its published 346.8 tokens/s stand with either: eight arrays do not need them. A chip with more arrays than two stacks can feed came out too fast.
2. **The wire plane was held to 45 nm's 0.8 um pitch while the die edge used 0.32.** With the first corrected, this alone would have left the 202 mm2 die 0.66 TB/s.

Both are in `accuracy.bus_edge`, which is not the default ([edge_wires.md](edge_wires.md)). The first run made the corrections from outside.

A trap avoided: the engine lets an array use the ports of one SRAM region, so with more arrays than regions several starve. Here every array has its own region. The eight-region layout was run as well for the best chips.

## Where it turns round

- **More wires.** With twice a whole side of bus at 840 mm2 HBM binds, and more HBM stacks are the next thing to buy. Not run.
- **Fewer users.** All of this is at 16 users. With one, every tile serves one token, so by hand the bus binds at even fewer arrays. Not run.
- **A model that fits on the die.** Its weights then never cross the bus and the three first terms bind again. At 0.32 mm2 a MiB, 840 mm2 hold 2.6 GiB: none of these models.
- **45 nm.** The hybrid model's rebalanced chip already waits for the bus for 47% of its step there.

## Against the predictions

As first run. The predictions for the new count are in [edge_wires.md](edge_wires.md).

| | Predicted | Found |
|---|---|---|
| 1. The right bus for the published 7 nm chip | 0 to 5% slower | no change |
| 2. The bus binds everywhere, HBM nowhere | all | all nine rebalanced chips; seven of nine plain ones, **miss**: Muse Glimmer waits for sums |
| 3. Rebalanced over plain, 7 nm | 1.00 to 1.15 | 1.06 to 1.25, **two of nine miss** |
| 4. Best plain counts | 16 to 32; 32 to 64 dense | 24 to 32; 28 to 64, **28 is a full die** |
| 5. 840 over 202 mm2 | 1.3 to 1.9 | 1.57, 1.92, 1.69, **one miss** |
| 6. Bus at 3 times the clock, 202 mm2 | 1.2 to 1.45 | 1.20 to 1.29 |
| 7. ASAP5's area over ASAP7's | 0.45 to 0.55 | 0.36 to 0.38, **miss** |
| 8. Its delay | 0.80 to 1.00 | 0.35 without and 0.43 to 0.46 with wires in the cells, **miss** |
| 9. 45 to 5 nm nearer 0.05 than 0.030 | 0.05 | 0.027 to 0.036, **miss** |
| 10. SRAM's share of the same chip | 1.4 times | 2.0 times, **miss** |
| 11. Two sides, 202 mm2, hybrid; HBM at 840 mm2 | 1.25 to 1.5; takes over | 1.49; takes over |
| 12. The spare area as SRAM, 512 ports | 1.00 to 1.10; under 1.03 dense | 0.94 to 1.00, **miss**; 0.96 to 1.00 |
| 13. 5 over 7 nm; the same with equal bus speed; the split | 1.2 to 1.5; within 1.10; to 1.15 | 1.45 to 1.55, **two miss**; 1.04 to 1.22, **four miss**; to 1.14 |
| 14. 45 nm, Muse Glimmer | 1.2 to 1.6 | 1.36 |
| 15. SRAM with 4,096 ports, 202 and 840 mm2; dense | 1.00 to 1.03 and 1.08 to 1.18; to 1.02 | 1.01 and 1.10; to 1.05, **two miss** |
| 16. The split with two sides | 1.15 to 1.35 | 1.12 to 1.45, **three of nine miss**, and most on the 202 mm2 die I had excepted |

I also wrote that an array with its share takes 1.5 mm2 at 7 nm. It takes 6.7 (the engine's drawing), so 28 and not 100 fit on the smallest die.

## Not shown

- No wires between cells, no clock tree, no placement: a real 5 nm block gains less than the synthesized one, since wires get slower as they get thinner.
- One free number was fitted at 5 nm: the drawn channel length at which ASAP5's transistor gives the currents of its own paper (43.8 and 35.4 uA a fin against 42.9 and 37.2). Its cards are for version 107 of the transistor model and ran in version 110.
- SRAM periods stay at 45 nm's scaling in the engine at every node.
- BF16 arrays are drawn about twice too large in the engine at every node. At their real size more plain arrays would fit on the 202 mm2 die.
- The bus wires are a count of tracks, not a floorplan.
