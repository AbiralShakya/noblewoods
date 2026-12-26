# Evidence bundles: what I expect before the runs

26 December 2026. Written before any bundle was made and before the rack steps were run again. Known already: the engine gives 305.6 tokens/s and 186.8 mJ a token for Qwen4-35B-A3B with 16 users on `nw45_vlsr_realistic` (one trial run), and the numbers the pages quote.

## The 18 bundles

Three chips (`nw45_vlsr_realistic`, `nw45_vlsr_realistic_128`, `nw45_vlsr2`), two models, 1, 16 and 64 users, 4,096 tokens, generating.

1. **Every speed and energy in the three chip files comes out again, to the digits quoted.** The only engine change since they were written, behaviour 11, touches GPU runs that charge launches.
2. **AccelForge does not plan everything.** The expert products and the vector work go to the analytic mapper. I expect 20 to 40% of the time of Qwen4-35B-A3B's step to sit in operations AccelForge did not plan, and under 10% of Qwen3-8B's.
3. **`--check` on the same computer gives the same numbers to the last digit.** Between the AccelForge and the analytic mapper it must fail.

## Pages against bundles

4. README.md, docs/CIRCUIT.md and docs/COMPARE.md: no number that disagrees. They were rewritten in the last days.
5. docs/results/: 40 to 80 numbers that disagree, nearly all in `one_corner.md`, `sum_readback.md`, `link_physics.md`, `arch_scale_tables_realistic.md` and `engine_fixes.md`, which were written before the wait for partial sums was part of the chip file (313.5 tokens/s and 180.2 mJ then).

## The rack tables

The stored steps of `nw45_vlsr_realistic` were made on 22 December, one chip at 51.03 ms. One chip now takes 52.35 ms. The wait for a sum is about 1.3 ms and sits in products every rank repeats (mixing the four residual streams), so a rank should lose the same 1.3 ms, not the same share.

| Qwen4-35B-A3B on `nw45_vlsr_realistic`, GB200 latency | Stored | Predicted |
|---|---:|---:|
| One chip | 51.03 ms | 52.35 ms |
| Expert, 8: chip's own step | 38.31 ms | 39.6 ms |
| Expert, 8: efficiency | 132% | 131% |
| Expert, 64: efficiency | 132% | 131% |
| Tensor, 8: chip's own step | 15.06 ms | 16.4 ms |
| Tensor, 8: efficiency | 42% | 39% |

6. **135% was never a result.** It is the new one-chip step over the old rank step: 52.35 / (38.27 + 0.46).
7. Qwen3-8B, one chip: 60.84 to 61.3 ms. Its tensor-parallel ranks lose 0 to 10%.
8. The older chip (`nw45_vlsr_fast`, first table): times within 1% of the stored ones, energy a token 2 to 6% higher, from HBM charged for random data.
