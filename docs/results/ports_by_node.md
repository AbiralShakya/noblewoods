# Twice the sum ports at 7 and at 5 nm (Dec 27, 2026)

**At 45 nm twice the partial-sum ports make the same die up to 1.60 times as fast. At 7 and 5 nm they are worth 1.05 to 1.13 on a chip with room for enough arrays, because the wires from the memory then limit it. There they save silicon: for the two dense models, 32 arrays with 64 ports each are as fast as the best plain chip, which needs 64 arrays, on about half the area.**

**7 nm is ASAP7 and 5 nm is ASAP5, open predictive kits and not a foundry's process.** 5 nm is the weaker of the two: ASAP5 has no cell library, so its logic is 0.366 of the area at 7 nm, from our synthesis with four cells; its clock period is taken as 0.67 of 7 nm's, an assumption, where the same synthesis says 0.43 to 0.46 before the wires between cells; and its wires are 7 nm's ([how](split_by_node.md#5-nm-is-the-engines-scaling-right)). Speeds are simulations by this repository's engine. No chip exists.

Decode, 16 users, 4,096 tokens, INT8 weights, two HBM4 stacks, wires counted from the stacks. Arrays of 64x64, 8 rows of weights loaded a clock, 16 vector lanes for each array. Only the ports change. Predictions, written first: [ports_by_node.md](../predictions/ports_by_node.md). `python repro/ports_by_node/run.py run`, about 10 minutes on 2 workers.

## The best plain chip, and the same chip with twice the ports

At 45 nm, for comparison: 1.16 on Qwen4-35B-A3B, 1.36 on Qwen3-8B and 1.60 on Muse Glimmer ([fair_baseline.md](fair_baseline.md)).

<!-- table:same -->

| Die | Model | Arrays | 32 ports | 64 ports | Times as fast | Best of each |
|---|---|---:|---:|---:|---:|---:|
| 7 nm, 202 mm2 | Qwen4-35B-A3B | 28 | 757 | 821 | **1.08** | 1.08 (28 arrays) |
| 7 nm, 202 mm2 | Qwen3-8B | 28 | 710 | 923 | **1.30** | 1.30 (28 arrays) |
| 7 nm, 202 mm2 | Muse Glimmer 30B | 28 | 296 | 469 | **1.58** | 1.58 (28 arrays) |
| 7 nm, 840 mm2 | Qwen4-35B-A3B | 32 | 778 | 846 | **1.09** | 1.09 (32 arrays) |
| 7 nm, 840 mm2 | Qwen3-8B | 64 | 1066 | 1146 | **1.07** | 1.07 (64 arrays) |
| 7 nm, 840 mm2 | Muse Glimmer 30B | 64 | 554 | 583 | **1.05** | 1.05 (64 arrays) |
| 5 nm, 202 mm2 | Qwen4-35B-A3B | 32 | 1177 | 1311 | **1.11** | 1.11 (32 arrays) |
| 5 nm, 202 mm2 | Qwen3-8B | 64 | 1503 | 1694 | **1.13** | 1.13 (64 arrays) |
| 5 nm, 202 mm2 | Muse Glimmer 30B | 64 | 777 | 855 | **1.10** | 1.10 (64 arrays) |

<!-- end -->

"Best of each" lets the chip with 64 ports choose its own number of arrays, among 16 to 28 on 202 mm2 and 32 to 120 on 840 mm2 at 7 nm, and 32 to 64 at 5 nm.

The 202 mm2 die at 7 nm behaves as 45 nm does: 28 arrays fill it before they use up the memory's wires. The two other dies have room for more arrays than two stacks can feed.

## Half of the arrays, twice the ports each

<!-- table:halves -->

| Die | Model | 64 arrays, 32 ports: tokens/s, mm2, mJ | 32 arrays, 64 ports | Speed | Logic area | Energy |
|---|---|---:|---:|---:|---:|---:|
| 7 nm, 840 mm2 | Qwen4-35B-A3B | 717, 443, 82 | 846, 227, 72 | **1.18** | 0.51 | 0.88 |
| 7 nm, 840 mm2 | Qwen3-8B | 1066, 443, 72 | 1076, 227, 69 | **1.01** | 0.51 | 0.97 |
| 7 nm, 840 mm2 | Muse Glimmer 30B | 554, 443, 135 | 554, 227, 128 | **1.00** | 0.51 | 0.95 |
| 5 nm, 202 mm2 | Qwen4-35B-A3B | 1093, 167, 74 | 1311, 87, 65 | **1.20** | 0.52 | 0.88 |
| 5 nm, 202 mm2 | Qwen3-8B | 1503, 167, 72 | 1548, 87, 64 | **1.03** | 0.52 | 0.90 |
| 5 nm, 202 mm2 | Muse Glimmer 30B | 777, 167, 128 | 800, 87, 117 | **1.03** | 0.52 | 0.92 |

<!-- end -->

Area is all that stands on the logic die. For Qwen3-8B and Muse Glimmer 64 arrays are the best plain chip, so the saving is against the best. For Qwen4-35B-A3B the best plain chip has 32 arrays too: there the ports give 1.09 and 1.11 times the speed and no area.

## Why

A tile of a dense product with $M$ tokens takes the slowest of these, for $A$ arrays with $p$ ports of 8 bytes each ([the whole equation](split_by_node.md#why-the-equation)):

$$t = \max\left(M,\ \frac{64\,M}{p},\ \frac{4096\,A}{B_{bus}}\right), \qquad \text{tiles a clock} = \frac{A}{t} = \min\left(\frac{A}{M},\ \frac{A\,p}{64\,M},\ \frac{B_{bus}}{4096}\right)$$

- With 32 ports the second term binds, and it holds only the product $A\,p$. **Half of the arrays with twice the ports have the same $A\,p$, and the same speed.** With $p = 64$ the first two terms are equal: every multiplier works.
- The third term has no $A$ in it. Once it binds, neither arrays nor ports help.

The ports are not free wire, but they need hardly any area: each array's local SRAM already has 64 one-port macros of 4 KiB and uses 32 at a time. In our routed 45 nm slices the second port cost no core area and 13% more wire ([array_layout.md](array_layout.md)). **Nothing with 64 ports was laid out at 7 or at 5 nm.**

## Against the predictions

Five of nine ranges held.

| | Qwen4-35B-A3B | Qwen3-8B | Muse Glimmer |
|---|---|---|---|
| 7 nm, 202 mm2 | 1.04 to 1.10: 1.08, held | 1.15 to 1.25: **1.30, missed** | 1.35 to 1.50: **1.58, missed** |
| 7 nm, 840 mm2 | 1.00 to 1.05: **1.09, missed** | 1.00 to 1.08: 1.07, held | 1.05 to 1.20: 1.05, held |
| 5 nm, 202 mm2 | 1.02 to 1.10: **1.11, missed** | 1.03 to 1.15: 1.13, held | 1.10 to 1.35: 1.10, held |

All four misses are on the low side: the wires bind later than I thought, on the small die above all. That half of the arrays would do was not predicted. It was seen in the runs, and the equation explains it.

Not run: other numbers of users, prompts, training, other array shapes, more than two stacks.
