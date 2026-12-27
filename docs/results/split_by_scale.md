# Which split of the die wins from one chip to a rack, forward and backward

27 December 2026 (UTC). **All network times are estimates, and so is the switch power behind `vlsr rack`'s joules, which this page does not use.** Chip times are simulations by the engine with both mappers; "equation" is an analytical estimate. No chip or rack exists. Predictions, committed first: [split_by_scale.md](../predictions/split_by_scale.md).

**Serving: of the five splits tried the winner is the same from one chip to 64, for a different reason at each scale; on Qwen3-8B at one chip it is level with ten plain arrays.** D wins at the engine's array area, E at the area of our slices ([array_area.md](array_area.md)). The exception is a pipeline of the dense model, where ten plain arrays beat D by 5 to 6%.
**Training: more multipliers win, and the 16-row loader is worth nothing.** But where the training chip wins it wins by 1 to 16%, and on Qwen4-35B-A3B it is 19 to 20% slower at serving on one chip. **One chip can do both; the better area of the array is worth far more (E runs 1.7 to 2.0 times as fast as D in training).**

| Split | Arrays | Rows loaded | Sum ports, bytes a clock | Lanes | Fits 840 mm2 |
|---|---|---:|---:|---:|---|
| A | 8 of 64x64 | 8 | 2,048 | x1 | today |
| D | 8 of 64x64 | 16 | 4,096 | x2.5 | today |
| 10 arrays | 10 of 64x64 | 8 | 5,120 | x1 | today |
| E | 8 of 128x64 | 16 | 8,192 | x3 | at the slices' area only |
| 11 of 128x64 | 11 of 128x64 | 8 | 5,632 | x1.25 | at the slices' area only |

A chip's area decides whether it fits, not how fast it is, so one table serves both cases.

## The map

Two numbers are the analytic mapper and AccelForge. "Waits for": the share of the chip's time that each resource limits, analytic mapper. "Its loader": D over D with 8 rows loaded. Bold: the training chip wins with both mappers. Decode: 4,096 tokens of context, INT8, 16 users a chip, or 16 a group under tp unless stated. Forward and backward: BF16, one sequence of 4,096 tokens a chip. A pipeline is its slowest stage.

| Model, pass, scale | A waits for | D waits for | D over A | its loader | 10 arrays over D | E over A | E waits for | 11 of 128x64 over E |
|---|---|---|---:|---:|---:|---:|---|---:|
| Qwen4-35B-A3B, decode, 1 chip | loader 40%, ports 40% | bus 45%, ports 28% | 1.64, 1.63 | 1.15, 1.15 | 0.84, 0.83 | 2.03, 1.99 | bus 64%, multipliers 20% | 0.84, 0.84 |
| Qwen4-35B-A3B, decode, tp 8 | ports 42%, multipliers 32% | multipliers 43%, lanes 21% | 1.51, 1.53 | 1.08, 1.08 | 0.81, 0.81 | 1.88, 1.89 | multipliers 47%, lanes 23% | 0.76, 0.76 |
| Qwen4-35B-A3B, decode, tp 16 | ports 41%, multipliers 32% | multipliers 53%, lanes 22% | 1.50, 1.50 | 1.09, 1.09 | 0.80, 0.80 | 1.83, 1.83 | multipliers 53%, lanes 26% | 0.76, 0.75 |
| Qwen4-35B-A3B, decode, tp 8, 16 users a chip | ports 55%, lanes 29% | multipliers 45%, ports 26% | 1.68, 1.91 | 1.03, 1.04 | 0.77, 0.74 | 2.55, 2.45 | multipliers 47%, lanes 20% | 0.70, 0.71 |
| Qwen4-35B-A3B, decode, ep 64 | ports 69%, lanes 27% | ports 53%, multipliers 24% | 1.91, 1.90 | 1.00, 1.00 | 0.82, 0.81 | 3.03, 2.95 | multipliers 52%, bus 17% | 0.74, 0.74 |
| Qwen4-35B-A3B, decode, pp 8 | ports 61%, loader 27% | ports 49%, bus 32% | 1.74, 1.41 | 1.11, 1.11 | 0.93, 0.92 | 2.45, 1.92 | bus 51%, multipliers 33% | 0.88, 0.87 |
| Qwen4-35B-A3B, forward, 1 chip | ports 85% | multipliers 93% | 1.46, 1.30 | 1.00, 1.00 | **1.05, 1.07** | 2.75, 2.44 | multipliers 89% | **1.06, 1.08** |
| Qwen4-35B-A3B, forward, tp 8 | ports 59%, lanes 23% | multipliers 86%, lanes 13% | 1.44, 1.32 | 1.00, 1.00 | 0.87, 0.91 | 2.52, 2.26 | multipliers 80%, lanes 19% | 0.85, 0.87 |
| Qwen4-35B-A3B, forward, ep 64 | ports 86% | multipliers 94% | 1.47, 1.31 | 1.00, 1.00 | **1.05, 1.07** | 2.79, 2.47 | multipliers 91% | **1.06, 1.08** |
| Qwen4-35B-A3B, forward, pp 8 | ports 92% | multipliers 97% | 1.48, 1.40 | 1.00, 1.00 | **1.11, 1.12** | 2.84, 2.69 | multipliers 94% | **1.14, 1.15** |
| Qwen4-35B-A3B, backward, 1 chip | ports 74%, multipliers 13% | multipliers 92% | 1.46, 1.12 | 1.00, 1.00 | **1.04, 1.07** | 2.73, 2.08 | multipliers 87%, lanes 11% | **1.03, 1.01** |
| Qwen4-35B-A3B, backward, tp 8 | ports 59%, lanes 28% | multipliers 83%, lanes 17% | 1.54, 1.29 | 1.00, 1.00 | 0.85, 0.88 | 2.68, 2.23 | multipliers 74%, lanes 25% | 0.81, 0.83 |
| Qwen4-35B-A3B, backward, ep 64 | ports 80%, lanes 11% | multipliers 87% | 1.49, 1.11 | 1.00, 1.00 | **1.03, 1.06** | 2.66, 1.97 | multipliers 79%, bus 11% | **1.02, 1.05** |
| Qwen4-35B-A3B, backward, pp 8 | ports 87% | multipliers 95% | 1.60, 1.07 | 1.00, 1.00 | **1.09, 1.13** | 3.07, 2.07 | multipliers 93% | **1.04, 1.02** |
| Qwen3-8B, decode, 1 chip | ports 71%, loader 27% | ports 66%, bus 33% | 1.84, 1.55 | 1.09, 1.20 | 1.00, 1.00 | 2.89, 2.35 | bus 51%, multipliers 48% | 0.94, 0.91 |
| Qwen3-8B, decode, tp 8 | ports 62%, loader 32% | ports 43%, bus 34% | 1.65, 1.49 | 1.09, 1.14 | 0.95, 0.85 | 2.31, 1.77 | bus 48%, multipliers 46% | 0.90, 0.88 |
| Qwen3-8B, decode, tp 16 | loader 50%, ports 41% | bus 45%, multipliers 29% | 1.48, 1.40 | 1.12, 1.21 | 0.88, 0.79 | 1.86, 1.70 | bus 56%, multipliers 36% | 0.86, 0.74 |
| Qwen3-8B, decode, tp 8, 16 users a chip | ports 64%, loader 31% | ports 52%, bus 30% | 1.78, 1.62 | 1.09, 1.19 | 0.95, 0.90 | 2.76, 2.44 | multipliers 48%, bus 46% | 0.90, 0.81 |
| Qwen3-8B, decode, pp 8 | ports 80%, loader 19% | ports 76%, bus 23% | 1.89, 1.44 | 1.07, 1.14 | **1.06, 1.05** | 3.24, 2.33 | multipliers 60%, bus 39% | 0.97, 0.96 |
| Qwen3-8B, forward, 1 chip | ports 84%, lanes 16% | multipliers 100% | 1.54, 1.36 | 1.00, 1.00 | **1.07, 1.08** | 2.95, 2.60 | multipliers 83%, lanes 17% | **1.09, 1.09** |
| Qwen3-8B, forward, tp 8 | ports 78%, lanes 18% | multipliers 98% | 1.51, 1.38 | 1.00, 1.00 | **1.01, 1.03** | 2.86, 2.60 | multipliers 82%, lanes 18% | **1.01, 1.04** |
| Qwen3-8B, forward, pp 8 | ports 90%, lanes 10% | multipliers 100% | 1.53, 1.41 | 1.00, 1.00 | **1.12, 1.13** | 2.96, 2.73 | multipliers 89%, lanes 11% | **1.16, 1.16** |
| Qwen3-8B, backward, 1 chip | ports 89% | multipliers 95% | 1.52, 1.08 | 1.00, 1.00 | **1.11, 1.12** | 2.94, 2.09 | multipliers 92% | 1.14, 0.99 |
| Qwen3-8B, backward, tp 8 | ports 83%, lanes 10% | multipliers 94% | 1.50, 1.10 | 1.00, 1.00 | **1.05, 1.09** | 2.88, 2.12 | multipliers 90% | **1.04, 1.04** |
| Qwen3-8B, backward, pp 8 | ports 93% | multipliers 97% | 1.60, 1.05 | 1.00, 1.00 | **1.15, 1.16** | 3.13, 2.06 | multipliers 95% | **1.12, 1.01** |

Ports alone and the 128x64 array beat D at none of the 25 points with either mapper; both are in `engine.json`.

## Four results

**1. Experts over 16 or more chips need no fast loader.**
- *Why:* an expert then serves at least as many tokens as its loading takes clocks.
- *Equation:* $t = \max(M, R/r, 8CMA/P)$. One chip: $M = 1.26$, so A takes $\max(1.26, 8, 2.5) = 8$ and D waits 6 for the bus. At ep 64: $M = 32$, A takes $\max(32, 8, \mathbf{64}) = 64$ and D 32. The ports take over.
- *Control:* D with 8 rows loaded. The loader is worth 1.15, 1.14, 1.11, 1.07, **1.00**, 1.00, 1.00 on 1, 2, 4, 8, 16, 32, 64 chips. At ep 64 D's ports are worth 1.59 and its lanes 1.31.
- *Turns at* $M = R/r = 8$ tokens an expert: 16 chips with 16 users each. With fewer users it takes more chips.

**2. The wait for a sum never decides.** This was the open question of tensor parallelism.
- *Why:* eight separate sums a block fill the time.
- *Equation:* at tp 16 `in_proj_qkv` leaves 1 block an array. $S B t \ge hR + 2$: A $8 \cdot 32 = 256 \ge 66$, D $128 \ge 66$, E $128 < 130$.
- *Control:* the wait switched off. A and D change by 0.0%, E by 1.7% at tp 8 and 2.0% at tp 16.
- *Turns* when a chip keeps few sums a block: with one, D has $16 < 66$. What tensor parallelism does cost is idle arrays and copied work: from 8 to 16 chips Qwen4-35B-A3B gains 1.13 to 1.16 times on A, D and E alike.

**3. In training a tile has thousands of tokens, so multipliers bind, once the ports carry the activations too.**
- *Why:* $M = 4{,}096$ dwarfs $R/r$, and BF16 uses half of the columns, so today's ports just feed the sums.
- *Equation:* A in BF16: sums $8 \cdot 32 \cdot 8 M / 2048 = M$. If the activations come from the same SRAM, 2 bytes a row, add $2 \cdot 64 \cdot 8 M / 2048 = M/2$. So A needs 1.5 times its ports, and no more.
- *Control:* 1.5 times the ports gives all that twice gives: 1.34 of 1.34 forward, 1.30 of 1.32 backward (analytic). The loader: 1.00 everywhere.
- *Turns on the mapper.* On a backward pass AccelForge gives the ports 1.00 to 1.01, the analytic mapper 1.22 to 1.52. In RTL one read of the activations a turn costs 2.3% ([full_rate.md](full_rate.md)), which favours the lower number. **Open:** no RTL of a backward pass exists.

**4. A training chip is a small step from the serving chip.**
- *Why:* both are limited by multipliers there, and area moved from lanes and loader buys at most 1.25 to 1.4 times the multipliers.
- *Equation:* 10 arrays against 8 is 1.25; the lanes' work, up to 17% of D's time, then takes 2.5 times as long.
- *Control:* Qwen4-35B-A3B at tp 8. Every chip repeats the mixing of the residual streams, which is work for lanes, and there the serving chip wins training too, by 10 to 18% at today's area.
- *Turns* at 76 to 82% of a chip's time spent training Qwen4-35B-A3B (10 arrays for D, one chip). On Qwen3-8B ten arrays serve as fast as D on one chip and train 9 to 10% faster, but lose 5 to 21% of the serving speed under tp.

## The network

It adds the same seconds to every split, so **it cannot change an order. It can only make the difference small:** under 3% from $n = (T_{slow} - 1.03\,T_{fast})/0.03$. Analytic mapper:

| Decode | Network, ms: A100 fit; GB200 published | D over A: chip alone; with each | D and A tied from | E over D: chip alone; with each | E and D tied from |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B, tp 8 | 5.0; 2.4 | 1.51; 1.34, 1.41 | 157 ms | 1.24; 1.15, 1.18 | 55 ms |
| Qwen4-35B-A3B, tp 16 | 9.9; 4.6 | 1.50; 1.23, 1.33 | 134 ms | 1.22; 1.09, 1.13 | 43 ms |
| Qwen4-35B-A3B, ep 64 | 28.2; 0.46 | 1.91; 1.38, 1.89 | 604 ms | 1.59; 1.19, 1.57 | 241 ms |
| Qwen3-8B, tp 16 | 8.0; 3.4 | 1.48; 1.17, 1.27 | 65 ms | 1.26; 1.08, 1.13 | 27 ms |

- Every tie is at least 3 times the slower estimate. In training the network is at most 6% of a pass, so nothing turns.
- **If the network ran beside the chip and not after it,** a step would last as long as the longer of the two. With the A100 fit E would then tie D at tp 16 (9.9 ms against 8.4 and 6.9) and at ep 64 (28.2 against 20.6 and 13.0). **Open:** the tools add the two.
- The two estimates of an all-to-all over 64 chips are 61 times apart. Neither was measured on such a network ([arch_scale.md](arch_scale.md)).

## What the tools take

- `vlsr rack --formats chip` takes our chip files, and all three passes. It is the same path as here.
- Without `--formats` it divides the one-chip step evenly, so every split keeps its one-chip ranking. That cannot answer this question.
- **`vlsr rack --strategy pp --phase train_bwd` (or `train_fwd`) refuses unless `--optimizer` is given.** We name AdamW; no optimizer step is priced.
- E and the 11 arrays do not fit at the engine's array area, so `vlsr rack` refuses them. Here the area of an array is replaced in the process, as in `repro/array_area`.
- Training Qwen4-35B-A3B needs 136 to 295 GB on some points and a chip has 103. Those are priced as if it fitted: forward on one chip and tp 8, backward on one chip and ep 64.

## Against the prediction

- **Right:** the equation names the winner at 24 and 25 of 25 points among today's chips, and at 24 and 23 with the larger ones. Where it is wrong its choice loses at most 4.1%. The loader's worth by scale; ep 64 at 1.90; no loader in training; the exception at tp 8.
- **Miss:** the wait. I read "30% of E's time is limited by the wait" as its cost. It is 2%: the next limit is right behind.
- **Miss:** ports in training. The equation leaves out activations read from local SRAM, so it says 1.00 to 1.06 where the analytic mapper finds up to 1.5. Its gains over A are 12% off at the median over all points, not under 10%: 2.5% in decode with the analytic mapper, 34% in training.
- **Miss:** one winner for all decode. My own table already had ten arrays ahead for Qwen3-8B as a pipeline.
- **Miss:** the training chip loses 19 to 20% of Qwen4-35B-A3B's serving speed, not 5 to 17%.

## Open

- Traffic: a rack that serves is rarely full, and experts are not picked evenly. The busiest chip has more than 32 tokens an expert.
- Energy, and the refresh buffer when channels refresh at different times.
- E's layout: [array_area.md](array_area.md) calls its lead over D not settled.
- The optimizer step, recomputation and mixed splits (ep with tp).

```bash
python repro/split_by_scale/scale_splits.py equation      # the predictions, 20 seconds on 16 cores
OMP_NUM_THREADS=1 python repro/split_by_scale/scale_splits.py engine       # 450 points, about 12 minutes on 16 cores
OMP_NUM_THREADS=1 python repro/split_by_scale/scale_splits.py controls     # results 1 to 3, two minutes
python repro/split_by_scale/scale_splits.py network
python repro/split_by_scale/scale_splits.py score         # every table
```
