# Prediction: which split wins from one chip to a rack, forward and backward

Written 26 December 2026, 6:50 PM Pacific, from the whole-step equation of [what_vlsr_adds.md](../results/what_vlsr_adds.md) (its second version, fitted on two one-chip points) and before the engine ran on any split at scale. The answers are in `repro/split_by_scale/equation.json`.
Seen before: the one-chip decode answers of the engine for most of these chips, and seven trial runs of single points of D that gave its seconds and nothing to compare them with. Result: [split_by_scale.md](../results/split_by_scale.md).

## The tile

$$t = \max\left(M,\ \frac{R}{r},\ \frac{8CMA}{P}\right),\qquad \text{and with } B \text{ blocks in turn and } S \text{ sums a block: } S B t \ge hR + 2 .$$

Clocks of an INT8 tile ($C = 64$), with the bus at 5,434 bytes of weights a clock. A tile of $R$ rows holds $64R$ weights, so the bus needs $64RA/5434$ clocks. In brackets, multiplications a clock of the whole chip, in thousands.

| | Tokens $M$ | A | ports | 128x64 | D | E |
|---|---:|---:|---:|---:|---:|---:|
| $R/r$; $8CA/P$ | | 8; 2 | 8; 1 | 8; 1 | 4; 1 | 8; 0.5 |
| Expert, one chip, 16 users | 1.26 | 8 (5) | 8 (5) | 8 (5) | 6 bus (7) | 12 bus (7) |
| Expert, tp 16 | 1.26 | the same | | | | |
| **Expert, ep 64** | **32** | **64 sums (16)** | 32 (33) | 32 (33) | 32 (33) | 32 (66) |
| Dense, 16 users a group | 16 | 32 sums (16) | 16 (33) | 16 (33) | 16 (33) | 16 (66) |
| Dense in training, INT8 for comparison | 4,096 | 2M | M | M | M | M |
| **Dense in training, BF16** ($C = 32$) | 4,096 | **M** | M | M | M | M |

**The wait.** `in_proj_qkv` of Qwen4-35B-A3B has 8,192 outputs: 128 blocks. At tp 16 a chip holds 8 of them, one an array. With $S = 8$: A has $8 \cdot 1 \cdot 32 = 256 \ge 66$, D $8 \cdot 1 \cdot 16 = 128 \ge 66$, and **E $8 \cdot 1 \cdot 16 = 128 < 130$**. So it reaches the tall arrays first, and only by a hair. Products with fewer blocks than arrays already lose arrays.

## Which wins

Times as fast as A, by the equation. "Slices" are chips that fit only at the array area of [array_area.md](../results/array_area.md).

| | ports | 128x64 | D | D, old loader | 10 arrays | *E (slices)* | *11 of 128x64 (slices)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B, decode, 1 chip | 1.21 | 1.18 | **1.62** | 1.41 | 1.38 | ***2.00*** | *1.72* |
| tp 8 | 1.20 | 1.12 | **1.52** | 1.43 | 1.28 | ***1.98*** | *1.55* |
| tp 16 | 1.18 | 1.10 | **1.53** | 1.41 | 1.27 | ***1.96*** | *1.52* |
| ep 64 | 1.47 | 1.39 | **1.90** | **1.90** | 1.60 | ***3.10*** | *2.33* |
| pp 8 | 1.39 | 1.33 | **1.71** | 1.55 | 1.61 | ***2.36*** | *2.15* |
| forward, 1 chip | 1.06 | 1.07 | 1.16 | 1.16 | **1.22** | *2.17* | ***2.31*** |
| backward, 1 chip | 1.06 | 1.05 | 1.16 | 1.16 | **1.21** | *2.15* | ***2.30*** |
| backward, tp 8 | 1.02 | 1.05 | **1.25** | **1.25** | 1.10 | ***2.17*** | *1.84* |
| backward, ep 64 | 1.05 | 1.05 | 1.15 | 1.15 | **1.20** | *2.04* | ***2.15*** |
| Qwen3-8B, decode, 1 chip | 1.50 | 1.50 | **1.84** | 1.67 | 1.75 | ***2.68*** | *2.58* |
| tp 16 | 1.26 | 1.31 | **1.54** | 1.38 | 1.37 | ***1.96*** | *1.81* |
| backward, 1 chip | 1.00 | 1.00 | 1.07 | 1.07 | **1.19** | *2.07* | ***2.37*** |

1. **Decode: the winner does not change with scale.** D at today's area, E at the slices'.
2. **What D wins with does change.** Its loader is worth 1.15 times on one chip, 1.07 to 1.08 under tensor parallelism and 1.00 at ep 64, where its lanes give the rest.
3. **ep 64 raises D's gain to 1.90,** since every expert tile now waits for its sums on A. It raises E's more, to 3.1.
4. **The wait takes under 2% of a step on A and D at any scale, and 25 to 30% on E under tensor parallelism** of Qwen4-35B-A3B.
5. **Training: neither ports nor loader matter.** Multipliers do, then lanes. So a training chip differs: ten arrays with old loader and lanes beat D by 2 to 15%, except under tp 8 on Qwen4-35B-A3B, where the mixing of the residual streams is copied on every chip and wants lanes.
6. **One chip for both.** The serving chip gives up 5 to 13% in training at today's area (one chip, pp), and the training chip 5 to 17% in decode on one chip.
7. **The network cannot change an order.** It adds the same seconds to every split. It can make the difference small.
8. **The engine** gives the same winner among today's chips in at least 80% of points with the analytic mapper, and gains within 10% of the table at the median.

What would refute it: a point where the ports alone, or the 128x64 array, beat D by more than 3%; or a loader that still helps at ep 64 or in training.
