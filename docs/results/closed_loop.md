# One chip, its parts run against each other (Dec 26, 2026)

**The comparison holds and the speeds do not.** With each part's result fed into the others, the split of [fixed_area.md](fixed_area.md) stays 1.60 to 1.63 times the baseline at every clock. But the engine's clock is one that our own layouts, at the slow corner of their library, do not reach: with today's circuits the split gives **285 tokens a second and not 491**, and the baseline 175 and not 306.

Qwen4-35B-A3B, decode, 16 users, 4,096 tokens, INT8 weights, partial sums beside the arrays. Steps are simulations by this engine, memory stalls by Ramulator, clocks from layouts of single cells and of 8-column slices. No chip exists. Predictions, written first: [closed_loop.md](../predictions/closed_loop.md).
`python repro/closed_loop/loop.py run`, then without `run`: under two minutes. Both need Ramulator (`physical/ramulator/install.sh`) and the first a C++ compiler.

## What was apart

| Part | Its own answer | The clock it assumed |
|---|---|---:|
| The step, by the engine | 491 tokens/s against 306 | 6.02 ns: typical times 1.92, a factor of low-threshold transistors |
| Memory stalls, by Ramulator | the split needs 640 to 768 KiB of buffer | 6.02 ns |
| The INT8 slices, routed | the same clock for both chips | 6.28 and 6.32 ns, the library's slow corner |
| The BF16 cell, routed ([one_corner.md](one_corner.md)) | | 8.35 ns, same corner |
| The vector lane, routed (same page) | | 10.77 ns, same corner |

Attention runs in BF16 and the norms in the lanes, and the die has one clock: the slowest part sets it. So the INT8 slices' 6.3 ns is not a clock for the chip.

## The loop

1. The clock stretches every time on the die: arrays, SRAM, lanes and the bus, which runs at twice the arrays' clock. The memory's own times stay.
2. A slower array asks for weights more slowly. The replay runs again at that rate, with the same buffer.
3. Its stalls replace the engine's own allowance for refresh in the experts.
4. If memory became the slowest term of an operation, the plan would have to be made again. **It does for none**, at any clock here, so the plan stands and the loop ends after one turn.

<!-- table:loop -->

| Clock of the die | Buffer, KiB | Baseline: extra clocks of the experts, tokens/s | The split | Ratio |
|---|---:|---:|---:|---:|
| 6.02 ns, the engine's | 256 | 9.0%, 302.3 | 11.0%, 485.9 | 1.61 |
| | 768 | 0.4%, 312.0 | 0.5%, 509.0 | 1.63 |
| 6.30, if only the INT8 arrays counted | 256 | 8.1%, 290.1 | 11.6%, 463.4 | 1.60 |
| | 768 | 0.3%, 298.4 | 0.5%, 486.8 | 1.63 |
| 6.80, one more register in the BF16 cell and the lane | 256 | 7.2%, 269.6 | 10.1%, 432.2 | 1.60 |
| | 768 | 0.3%, 276.5 | 0.4%, 451.1 | 1.63 |
| 8.35, today's BF16 cell | 256 | 4.3%, 221.9 | 8.0%, 355.2 | 1.60 |
| | 512 | 0.2%, 225.2 | 0.3%, 367.6 | 1.63 |
| **10.77, today's vector lane** | 256 | 0.2%, 174.6 | 4.6%, 279.5 | 1.60 |
| | 512 | 0.2%, 174.6 | 0.2%, **285.1** | 1.63 |

<!-- end -->

At 6.02 ns the replays give the clocks published in [hbm_replay.md](hbm_replay.md) again, and the last row there agrees with a separate run of both chips priced in one piece with these buffers, 312 and 510.

## What the loop found that the parts did not

- **The ratio is safe, the level is not.** Both chips wait for parts on the same clock, so it cancels. Quote the ratio; quote tokens a second only with the clock beside them.
- **A slow clock needs less buffer.** The refresh lasts 620 ns whatever the clock is, and a slower array takes fewer bytes in that time: at 8.35 ns 512 KiB do what takes 768 at 6.02. Buffer and clock cannot be chosen apart.
- **The next thing to build is a register in the vector lane, not another array.** From 10.77 to 6.80 ns is 1.58 times on both chips, about what all of the split's changes give together.

## Against the predictions

| | Predicted | Found |
|---|---|---|
| Ratio within 3% of 1.61 | yes | 1.60 to 1.63 |
| The split at 6.30, 8.35, 10.77 ns, 256 KiB | about 470, 358, 280 | 463, 355, 280 |
| Its experts' extra clocks there | 10%; 5 to 8%; 2 to 5% | **11.6%, miss**; 8.0%; 4.6% |
| The baseline's | 8%; 2 to 5%; under 2% | 8.1%; 4.3%; 0.2% |
| One turn is enough | yes | yes |

6.80 ns was added after the first run, since one_corner.md recommends that pipeline.

## Not in the loop

- **6.80 ns is an estimate.** The added registers make a BF16 sum come back later and cost area; neither is counted. [one_corner.md](one_corner.md) prices such a chip in full, with other tiles.
- The bus is taken to follow the arrays' clock. If it kept its own, experts would gain at the slow clocks.
- Low-threshold transistors would make 6.02 ns right, and leak more. The library we lay out in has none.
- Voltage, temperature, the shared SRAM as a home for the sums, and the energy of a slower chip.
