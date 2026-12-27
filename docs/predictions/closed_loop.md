# One chip, its parts run against each other: predictions (Dec 26, 2026, before the runs)

The engine's step, the memory replay and the layouts were made apart, each with a clock of its own. Here the layout's clock goes into the step and into the replay, the replay's stalls go back into the step, and the buffer they ask for goes into the area.
Qwen4-35B-A3B, 16 users, INT8 weights; the baseline and the split of [fixed_area.md](../results/fixed_area.md).

Four clocks, slow corner: 6.02 ns, the engine's; 6.30, the INT8 slices as routed (6.32 and 6.28); 8.35, a BF16 cell laid out for the same library ([one_corner.md](../results/one_corner.md)), which attention needs; 10.77, today's vector lane at that library.

**What should happen.** Every part on the die runs from one clock, so its times stretch together and the memory's do not. Memory binds nothing here, so no plan changes. But a slower array asks for weights more slowly, and a buffer that lasts for a fixed number of bytes lasts longer: buffer needed = 620 ns times the rate.

| | 6.02 ns | 6.30 | 8.35 | 10.77 |
|---|---:|---:|---:|---:|
| The split's rate, TB/s | 0.90 | 0.86 | 0.65 | 0.50 |
| Buffer it needs, KiB, by hand | 546 | 522 | 394 | 305 |
| Extra clocks of its experts at 256 KiB | 11% (published) | 10% | 5 to 8% | 2 to 5% |
| Extra clocks of the baseline's experts at 256 KiB | 9% (published) | 8% | 2 to 5% | under 2% |
| The split's tokens a second | 491 | about 470 | about 358 | about 280 |

1. The ratio of the two chips stays within 3% of 1.61 at every clock.
2. Tokens fall a little less than the clock does, by one or two points, because the stalls shrink.
3. The loop settles after one turn: the stalls change the step by under 2%, and nothing that changes feeds back into the clock.
