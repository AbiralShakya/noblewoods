# GPU attention as a schedule of units: predictions (Dec 22 2026)

Written before `vlsr/gpu_attention_schedule.py` ran. Already seen: the forward bars of FlashAttention-2, 3 and 4 and their ablations. Not seen: FlashAttention-4's backward figures (6 and 7).
So the forward scores test constants and transfer, not a blind guess. Only the backward prediction is blind.

**The rule that sets overlap.** FlashAttention-4 says Hopper tensor cores write their accumulators to registers and block on it, and that Blackwell writes to tensor memory and does not. We read that as: on the A100
and H100 a warpgroup's exponentials and the tensor cores take turns, while single-precision work overlaps; on the B200 all units overlap, up to the dependences of the tile loop. This reading was chosen after
seeing that 1,408 tensor cycles plus 704 exponential cycles give 659 TFLOP/s where the H100 ablation measured 661.

**The one fitted constant.** Cycles to start and finish a thread block (`row_cycles`), fitted on lengths 512, 2,048 and 8,192 of one curve: H100, 128-wide heads, no mask. The same number is used on every GPU.

| | Expected error in time (prediction / measured - 1) |
|---|---|
| H100, the fitted curve's other points | within 4% |
| H100, the other five curves | median within 6%, worst 25% (256-wide, 512 tokens) |
| A100, FlashAttention-2, four curves | 5 to 15% too fast |
| B200, FlashAttention-4 forward, long | 20 to 25% too fast (it was 31% too slow with the units in turn) |
| H100 ablations: no pipelining, no warp specialization (582, 570) | not separated from the full kernel: 10 to 15% too fast |

## Backward on the B200, written before opening FlashAttention-4's Figures 6 and 7

TFLOP/s, 128-wide heads, 32k tokens a batch, FLOP counted as the paper does (2.5 times forward). "Schedule" is the model. "Best guess" takes 22% off it, the amount by which the same model is too fast on the
long forward points. The schedule says shared memory binds (2,688 cycles a block against 2,585 for the tensor cores and 1,024 for exponentials).

| Tokens | No mask, schedule | No mask, best guess | Causal, schedule | Causal, best guess |
|---:|---:|---:|---:|---:|
| 1,024 | 1826 | 1424 | 1475 | 1150 |
| 2,048 | 1961 | 1530 | 1745 | 1361 |
| 4,096 | 2037 | 1589 | 1925 | 1502 |
| 8,192 | 2077 | 1620 | 2028 | 1582 |
| 16,384 | 2097 | 1636 | 2083 | 1625 |
| 32,768 | 2108 | 1644 | 2112 | 1648 |

I expect the schedule 15 to 35% too fast at long lengths and worse at 1,024. The paper's text already says shared memory is the bottleneck, so the named limit is not a prediction.
