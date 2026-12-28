# The best plain chip against the best rebalanced one, same die (Dec 27, 2026)

**Take a plain chip that no other plain chip beats on all three models, and give each of its eleven arrays twice the partial-sum ports. Nothing else changes, the area is the same 835 mm2, and at 16 users it runs 1.16 times as fast on Qwen4-35B-A3B, 1.29 on Qwen3-8B and 1.44 on Muse Glimmer.** With one user and 4,096 tokens it gains 1 to 2%.

**Corrected on 28 December 2026: "best plain chip" means the best of 64-row arrays.** Arrays of 128 rows were tried here only with twice the ports and the wide loader, and counted as rebalanced. With no more ports for each multiplier they need half as many sums, and they take the gain away: on arrays at their corrected size and a clock of 6.79 ns, arrays twice as tall with 64 ports each give 510.5, 578.0 and 266.8 tokens/s, where the best 64-row chip with twice the ports gives 491.2, 552.9 and 274.4 (simulations; seven arrays on the first model, eight on the others). No 128-row slice of ours has been routed clean.

With a chip chosen for each model on both sides, and loader, lanes and arrays free as well, the gain at 16 users is 1.18, 1.39 and 1.44.

**If a sum may live only in the SRAM beside its array, as in our RTL and every slice we laid out, the ports are worth 1.16, 1.49 and 1.76.** The plain chip's way out is to keep some sums in the shared SRAM. The engine allows it and charges nothing for the wires; nobody here has built that path.

**Corrected the same day: this page said 1.36 and 1.60 for the two dense models.** The engine ran each product in one kernel with its activation function, a slower plan for the plain chip than running them apart ([training_ports.md](training_ports.md)). Every chip was priced again with the faster of the two. The first runs are kept in `screen.json` and `finals.json`.

Decode, 4,096 tokens, INT8 weights, 45 nm, the engine's published clock of 6.02 ns ([closed_loop.md](closed_loop.md) says what that is worth), the engine's areas. Simulations; no chip exists. Rules and predictions, written first: [fair_baseline.md](../predictions/fair_baseline.md). `EPILOGUE=faster JOBS=7 python repro/fair_baseline/run.py screen`, then `finals`: 47 minutes on 7 cores; the first resumes. Without a word it makes the tables.

## The rules

**Plain:** arrays of 64x64 as published, 32 sum ports each, 8 weight rows a clock. **Rebalanced:** 64 ports, a 16-row loader, or both, or arrays of 128x64. Both sides choose freely how many arrays, lanes and MiB of shared SRAM, and where the sums and the recurrent state live. 422 designs, 191 fit.

## One chip for all three models

<!-- table:pair -->

| 11 arrays, 2 MiB shared, as many lanes on the die as the published chip, 835 mm2 | Users | 32 ports an array | 64 ports | Times as fast | With the analytic mapper |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 1 | 122.1 | 123.6 | 1.01 | 1.01 |
|  | 16 | 371.9 | 431.1 | **1.16** | 1.17 |
|  | 64 | 453.3 | 549.0 | 1.21 | 1.22 |
| Qwen3-8B | 1 | 88.7 | 90.8 | 1.02 | 1.00 |
|  | 16 | 340.4 | 440.7 | **1.29** | 1.49 |
|  | 64 | 359.8 | 462.2 | 1.28 | 1.49 |
| Muse Glimmer 30B | 1 | 28.4 | 28.6 | 1.01 | 1.00 |
|  | 16 | 143.9 | 207.4 | **1.44** | 1.80 |
|  | 64 | 118.1 | 214.4 | 1.82 | 1.81 |

<!-- end -->

**Three plain chips are level** as all-round chips, within 0.1%: by the rule below the first of them wins by a hair. The table above is the third, which is the best plain chip outright on Qwen3-8B and level with the best on Muse Glimmer, and which fills its die. What the ports are worth depends on the choice:

<!-- table:tie -->

| Plain chip | mm2 | Its worst model, of the best rebalanced chip's speed | Twice the ports: Qwen4-35B-A3B, Qwen3-8B, Muse Glimmer |
|---|---:|---:|---:|
| 10 arrays, 2 MiB, lanes 1.5 | 808 | 69.4% | 1.18, 1.24, 1.35 |
| 10 arrays, 4 MiB, lanes 1.5 | 832 | 69.4% | 1.10, 1.24, 1.35 |
| 11 arrays, 2 MiB, lanes 1 | 835 | 69.4% | 1.16, 1.29, 1.44 |
| 10 arrays, 2 MiB, lanes 1 | 773 | 68.2% | 1.17, 1.23, 1.34 |

<!-- end -->

**Why.** A tile that serves 16 tokens multiplies for 16 clocks and moves its sums for 32 with 32 ports, 16 with 64. More arrays do not mend that: each brings its own wait. With one user the tile multiplies for one clock and waits for its weights, so ports do nothing.
**What it costs.** The SRAM blocks are there already; half of them rest in every clock. In a routed 8-column slice the second port's wires came to 6% more than the first's and the block had to be made wider ([array_layout_d.md](array_layout_d.md)). It needs the placement rule of [sum_ports.md](sum_ports.md), or every sum is wrong.

## A chip for each model, 16 users

<!-- table:each -->

| | Best plain chip | mm2 | tokens/s | Best rebalanced chip | mm2 | tokens/s | Ratio |
|---|---|---:|---:|---|---:|---:|---:|
| Qwen4-35B-A3B | 9 arrays, 4 MiB, lanes 2.5 | 839 | 420.5 | 8 arrays, 4 MiB, lanes 2.5, ports and loader | 805 | 494.7 | **1.18** |
| Qwen3-8B | 11 arrays, 2 MiB, lanes 1 | 835 | 340.4 | 11 arrays, 2 MiB, lanes 0.5, ports and loader | 839 | 471.5 | **1.39** |
| Muse Glimmer 30B | 10 arrays, 2 MiB, lanes 1.5 | 808 | 144.0 | 11 arrays, 2 MiB, lanes 1, ports | 835 | 207.4 | **1.44** |

<!-- end -->

- **The model with experts gains least**, against my prediction. Its plain chip has two ways out: lanes for the recurrent layers, and 4 MiB of shared SRAM as a second home for the sums. Take the second away, as in our RTL, and in the first runs the plain chip fell to 383.0 and the gain was 1.28.
- **Each model wants another chip.** Qwen4 wants lanes; the dense models want arrays and hardly any lanes. The all-round chip with ports is 13% behind the best for Qwen4, 7% behind for Qwen3-8B and is the best for Muse Glimmer.

## Against the predictions

A chip for each model on both sides:

| | Predicted | Found |
|---|---:|---:|
| Qwen4-35B-A3B | 1.20 to 1.40 | **1.18, just under** |
| Qwen3-8B | 1.00 to 1.30 | **1.39, miss** |
| Muse Glimmer | 1.00 to 1.30 | **1.44, miss** |
| Largest gain on the model with experts | yes | **no: the smallest** |
| One rebalanced chip within 5% of the best for each | yes | **no: 13%** |

I expected shared SRAM to rescue the dense models' plain chips. It does not once there are eleven arrays: the room went to arrays.

**For the search with the better plan** I predicted 1.12 to 1.17, 1.20 to 1.30 and 1.30 to 1.45 from the ports alone, and all three held ([training_ports.md](../predictions/training_ports.md)). I also predicted that the best plain chip would have 4 MiB of shared SRAM. It is level with two that have 2.

**A mistake on the way.** The first screen let the ninth array and those after it share the ports of eight SRAM regions, which starved the plain chips and gave 1.51 and 1.78. Every such design was run again with a region an array, and the faster counts.

## What turns it round, and what is not shown

- One user: level at 4,096 tokens.
- **The clock.** At the slow corner of the library every speed here falls, both sides alike ([faster_lane.md](faster_lane.md)).
- **BF16 weights.** An array has half as many BF16 cells, and today's ports nearly feed them.
- **The array's real size.** The engine draws arrays about twice too large. With smaller ones both sides would hold more of them and the bus at the die's edge would bind sooner; not run here.
- Prompts, training, energy, many chips, other contexts and the verdicts of `vlsr compare` are in [headline_everywhere.md](headline_everywhere.md). A layout wider than 16 columns is not made.
