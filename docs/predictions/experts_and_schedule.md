# Expert routing beyond the average, and one tile's schedule: predictions

Written on 26 December 2026, before the option, the trace files or the replay existed. Known at this point and not predictions: the audit's block equation (1.191 times at 128 users), its sampled busiest rank (155 of 128 on 64 ranks), and today's steps without the option.

## 1. Whole steps of Qwen4-35B-A3B with the binomial number of tokens an expert

Method: today's step, with its expert products scaled by the sum over experts of max(8, 2M) on 64 rows and max(8, M) on 128 rows, binomial over grouped. These are analytical estimates from a simulated step. Decode, 4,096 tokens, tok/s.

| Users | 8 of 64x64, today | predicted | 4 of 128x64, today | predicted | Ratio today | predicted |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 113.7 | 113.7 | 113.5 | 113.5 | 0.998 | 0.998 |
| 16 | 305.6 | 305.7 | 351.2 | 351.2 | 1.149 | 1.149 |
| 64 | 374.9 | 372.8 (-0.6%) | 453.9 | 453.6 (-0.1%) | 1.211 | 1.217 |
| 128 | 423.9 | 411.4 (-3.0%) | 529.2 | 529.0 (-0.05%) | 1.248 | 1.286 |

- `nw45_vlsr2` (128 rows) moves by less than 0.1% at every number of users.
- Every distinct token count becomes an operation of its own, each with its own fill and drain. That is an artefact of the engine's operation list, not of the schedule. It costs up to 0.3% at 128 users, on top of the table.
- **The headline at 16 users does not move**, because at 16 users almost no expert gets more than 4 tokens.

## 2. The busiest of 64 chips under expert parallelism

16 users a chip, 1,024 tokens, 4 experts a chip. Normal approximation with 64 independent chips: 153 assignments where the average is 128 (the audit sampled 155). At 1 user a chip about 15 where the average is 8. At 64 users a chip about 563 where the average is 512.

- The step of the busiest chip, network left out, against the average chip at 16 users: 3 to 4% longer on 64 rows, 2 to 3% on 128 rows.
- Expert parallelism alone, before the busiest chip, takes the taller array's lead at 16 users a chip from 1.15 to about 1.35: 32 tokens an expert are past both arrays' loading limit.

## 3. Measured routing in place of uniform

If a trace of this model can be used: fewer distinct experts at 16 users than the 102 of uniform routing, 85 to 97. Both chips gain 1 to 4%. The ratio at 16 users stays between 1.14 and 1.16; at 128 users it rises above section 1's 1.286, to about 1.30, because popular experts pass 4 tokens sooner.

## 4. One tile in RTL

A sum started in clock t is written in clock t + R + 1 and can be read from t + R + 2 on.

| Case | Schedule | Prediction |
|---|---|---|
| Expert, 1 token, 64 rows, 8 clocks a tile | 8 blocks take turns | read 2 clocks early, every sum wrong |
| Expert, 1 token, 128 rows, 8 clocks a tile | 16 blocks, one whole expert | read 2 clocks early, every sum wrong |
| Dense, 16 tokens, 64 rows, 32 clocks a tile | 2 blocks | read 2 clocks early, every sum wrong |
| Dense, 16 tokens, 128 rows, 16 clocks a tile | 8 blocks | read 2 clocks early, every sum wrong |
| All four | one block more (9, 17, 3, 9) | right |
| Loader, groups 8 (or 16) clocks apart, 8 clocks a tile | the groups of eight tiles fall in the same clock | wrong |
| Loader, groups 1 clock apart | no two in one clock, but weights are overwritten before the tile before has used them | wrong, in all but the first group's rows |
| Loader, groups 9 (or 17) apart | | right |

A dense tile does not need a whole idle tile. The bus is at most half busy, so the second fold can start 2 clocks late: predicted right, with a 2-clock stall. An expert tile keeps the bus busy in every clock, so its stall must be a whole tile of 8 clocks.

- Two simulators (Verilator and Icarus) give the same sums.
