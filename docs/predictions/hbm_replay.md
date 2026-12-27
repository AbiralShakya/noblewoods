# Weight streams replayed through Ramulator, stalls pushed back into the tiles: prediction

Written on 26 December 2026, before any replay ran. Qwen4-35B-A3B, 16 users. Baseline and D as in [fixed_area.md](../results/fixed_area.md). Everything predicted here is an analytical estimate; what it is compared with is a simulation.

**Given.** Arrays run at 0.166 GHz. A round of eight tiles takes 32 KiB of INT8 weights. HBM4: two stacks, 64 channels, 4.096 TB/s at the pins, all-bank refresh of 490 ns every 3.9 us. The buffer that puts reads back in order holds 256 KiB on both chips. The bus from the controllers to the arrays carries 0.90 TB/s of weights.

**Rule.** Buffer = (490 ns + 130 ns until a requested byte arrives) x the rate the tiles take. Below it, each refresh costs 490 ns less what the buffer covers.

| Product | Clocks a tile | Rate, TB/s | Buffer for no stall, KiB | Extra clocks at 256 KiB, all channels refreshing together |
|---|---:|---:|---:|---:|
| Baseline, dense | 32 | 0.17 | 103 | 0 |
| D, dense | 16 | 0.34 | 206 | 0 |
| Baseline, experts | 8 | 0.68 | 412 | +6% |
| D, experts, behind today's bus | 6.0 | 0.90 | 546 | +8% |
| D, experts, if the bus carried all the loader takes | 4 | 1.36 | 823 | +11% |

1. In steps of a power of two: 128 KiB for the baseline's dense product, 256 for D's, 512 for the baseline's experts, **1 MiB for D's experts**, with or without the bus.
2. D still gains at 256 KiB. Dense: 2.0 times, untouched. Experts: 1.33 without stalls, 1.30 with. The bus takes more from D than refresh does.
3. If the channels refresh at different times, a stripe always waits for some channel: at 256 KiB the baseline's experts lose about 40% (the repository's RTL says 41%) and D's about 65%. At 1 MiB both lose under 2%.
4. Bank conflicts cost under 1%: the streams are long, and only a change of expert opens a page out of order.
5. The engine's charge for the experts (refresh together, 256 KiB) is within 2 points of the replay on both chips.
6. A bus that carried the full 1.36 TB/s would need the larger buffer first: at 256 KiB it keeps about 1.45 of the 1.51 it would give over today's bus.
