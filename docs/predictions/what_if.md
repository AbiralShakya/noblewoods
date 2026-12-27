# What if one part of the chip were free? Predictions (Dec 26, 2026, before the run)

Qwen4-35B-A3B, decode, 16 users, 4,096 tokens, INT8 weights. Chips: the baseline (`nw45_vlsr_realistic`) and the split of [fixed_area.md](../results/fixed_area.md) with all ports, a 16-row loader, 2.5 times the lanes and 2 MiB of shared SRAM. Partial sums stay where the engine puts them.
Method: each operation takes the slowest of its terms; a free part has its term removed and everything else, the schedule included, stays. So each figure is the most that part could give without a new plan.

| Free | Baseline, times as fast | The split |
|---|---:|---:|
| Memory bandwidth (HBM and its wires) | 1.00 to 1.03 | 1.00 to 1.03 |
| Memory bandwidth and the bus across the die | 1.00 to 1.05: the loader takes 8 clocks a tile, the bus 6 | about 1.19: experts fall from 6 clocks to the loader's 4 |
| Local SRAM | 1.20 to 1.28: doubling its ports gave 1.20 | 1.00 to 1.05 |
| Multipliers and their loader | 1.10 to 1.30 | 1.05 to 1.20 |
| Vector lanes | 1.22 to 1.28 | 1.10 to 1.16 |
| Energy of every multiplication | 7% fewer joules a token | 10 to 15% fewer |

I expect no single part to give 1.3 on either chip, and all of them together far more: that is what a balanced machine looks like.
