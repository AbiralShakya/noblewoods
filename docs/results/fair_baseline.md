# The best plain chip against the best rebalanced one, same die (Dec 27, 2026)

**Take the plain chip that does best on all three models, and give each of its eleven arrays twice the partial-sum ports. Nothing else changes, the area is the same 835 mm2, and at 16 users it runs 1.16 times as fast on Qwen4-35B-A3B, 1.36 on Qwen3-8B and 1.60 on Muse Glimmer.** With one user it gains nothing at this context, and up to 1.11 at 32,768 tokens ([headline_everywhere.md](headline_everywhere.md)). Of 191 chips that fit 840 mm2, no rebalanced one does better on all three.

With a chip chosen for each model on both sides, the gain at 16 users is 1.19, 1.49 and 1.60. These replace the 1.61 of [fixed_area.md](fixed_area.md), whose baseline left room on its die and followed a poorer plan.

Decode, 4,096 tokens, INT8 weights, 45 nm, the engine's published clock of 6.02 ns ([closed_loop.md](closed_loop.md) says what that is worth), the engine's areas. Simulations; no chip exists. Rules and predictions, written first: [fair_baseline.md](../predictions/fair_baseline.md). `python repro/fair_baseline/run.py screen`, then `finals`: about half an hour on 5 cores; the first resumes.

## The rules

**Plain:** arrays of 64x64 as published, 32 sum ports each, 8 weight rows a clock. **Rebalanced:** 64 ports, a 16-row loader, or both, or arrays of 128x64. Both sides choose freely how many arrays, lanes and MiB of shared SRAM, and where the sums and the recurrent state live. 422 designs, 191 fit.

## One chip for all three models

<!-- table:pair -->

| 11 arrays, 2 MiB shared, as many lanes on the die as the published chip, 835 mm2 | Users | 32 ports an array | 64 ports | Times as fast | With the analytic mapper |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 1 | 121.7 | 123.1 | 1.01 | 1.01 |
| | 16 | 370.4 | 431.1 | **1.16** | 1.17 |
| | 64 | 451.1 | 548.7 | 1.22 | 1.22 |
| Qwen3-8B | 1 | 78.7 | 80.4 | 1.02 | 1.00 |
| | 16 | 314.4 | 428.2 | **1.36** | 1.49 |
| | 64 | 332.5 | 459.2 | 1.38 | 1.49 |
| Muse Glimmer 30B | 1 | 26.2 | 26.3 | 1.01 | 1.00 |
| | 16 | 125.6 | 201.0 | **1.60** | 1.80 |
| | 64 | 116.8 | 212.2 | 1.82 | 1.81 |

<!-- end -->

**Why.** A tile that serves 16 tokens multiplies for 16 clocks and moves its sums for 32 with 32 ports, 16 with 64. More arrays do not mend that: each brings its own wait. With one user the tile multiplies for one clock and waits for its weights, so ports do nothing.
**What it costs.** The SRAM blocks are there already; half of them rest in every clock. In a routed 8-column slice the second port's wires came to 6% more than the first's and the block had to be made wider ([array_layout_d.md](array_layout_d.md)). It needs the placement rule of [sum_ports.md](sum_ports.md), or every sum is wrong.

## A chip for each model, 16 users

<!-- table:each -->

| | Best plain chip | tokens/s | Best rebalanced chip | tokens/s | Ratio |
|---|---|---:|---|---:|---:|
| Qwen4-35B-A3B | 9 arrays, 4 MiB, 2.5 times the baseline's lanes, 839 mm2 | 416.5 | 8 arrays, 4 MiB, 2.5 times, ports and loader, 805 | 494.1 | **1.19** |
| Qwen3-8B | 11 arrays, 2 MiB, lanes as the baseline, 835 | 314.4 | 11 arrays, 2 MiB, half the lanes, ports and loader, 839 | 467.6 | **1.49** |
| Muse Glimmer 30B | the same | 125.6 | 11 arrays, 2 MiB, lanes as the baseline, ports, 835 | 201.0 | **1.60** |

<!-- end -->

- **The model with experts gains least**, against my prediction. Its plain chip has two ways out: lanes for the recurrent layers, and 4 MiB of shared SRAM as a second home for the sums. Take the second away, as in our RTL, and the plain chip falls to 383.0 and the gain is 1.28.
- **Each model wants another chip.** Qwen4 wants lanes; the dense models want arrays and hardly any lanes. The all-round chip with ports is 13% behind the best for Qwen4, 8% behind for Qwen3-8B and is the best for Muse Glimmer.

## Against the predictions

| | Predicted | Found |
|---|---:|---:|
| Qwen4-35B-A3B | 1.20 to 1.40 | **1.19, just under** |
| Qwen3-8B | 1.00 to 1.30 | **1.49, miss** |
| Muse Glimmer | 1.00 to 1.30 | **1.60, miss** |
| Largest gain on the model with experts | yes | **no: the smallest** |
| One rebalanced chip within 5% of the best for each | yes | **no: 13%** |

I expected shared SRAM to rescue the dense models' plain chips. It does not once there are eleven arrays: the room went to arrays.

**A mistake on the way.** The first screen let the ninth array and those after it share the ports of eight SRAM regions, which starved the plain chips and gave 1.51 and 1.78. Every such design was run again with a region an array, and the faster counts.

## What turns it round, and what is not shown

- One user: level at 4,096 tokens.
- **The clock.** At the slow corner of the library every speed here falls, both sides alike ([faster_lane.md](faster_lane.md)).
- **BF16 weights.** An array has half as many BF16 cells, and today's ports nearly feed them.
- **The array's real size.** The engine draws arrays about twice too large. With smaller ones both sides would hold more of them and the bus at the die's edge would bind sooner; not run here.
- Prompts, training, energy, many chips, other contexts and the verdicts of `vlsr compare` are in [headline_everywhere.md](headline_everywhere.md). A layout wider than 16 columns is not made.
