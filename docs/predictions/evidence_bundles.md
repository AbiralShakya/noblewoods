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

## What came out

Added after the runs; nothing above was changed.

| | Predicted | Found |
|---|---|---|
| 1 | every quoted speed and energy again | yes, all 18, to the digits in the chip files |
| 2 | 20 to 40% of the Qwen4-35B-A3B step not planned by AccelForge | **miss**. 52 to 58% of the step at 16 users is array work the analytic mapper planned: the expert products and attention. The vector lanes are 19 to 23% more. With one user it is 9 to 10% and 13 to 17% |
| 2 | under 10% for Qwen3-8B | yes, 1 to 2%, all vector |
| 3 | `--check` the same to the last digit; with the other mapper it fails | yes, all 18 on one computer; without AccelForge it fails and names the mapper |
| 4 | no disagreement in README.md, CIRCUIT.md, COMPARE.md | yes, among the 21 numbers there that could be placed; 8 could not |
| 5 | 40 to 80 in docs/results/ | about right in size, wrong in place. 14 flagged outright, 147 on 6 pages that record an older engine, now marked. `design/circuit_to_token.md` was the largest and I had not named it |
| 6 | 135% was never a result | **miss**. With one engine 8 chips give 134% and 16 to 64 give 135%. One chip slowed by 1.32 ms, but 1.13 of it is in expert products, which wait for the refresh of the memory. A chip of 64 reads few experts and slowed by 0.19 |
| 7 | Qwen3-8B, one chip 61.3 ms, ranks 0 to 10% slower | 61.31 ms, 0 to 1.2% |
| 8 | older chip: times within 1%, energy 2 to 6% higher | times the same, energy 1.0 to 4.5% higher |

Not predicted: at the same traffic **neither larger chip saves energy on Qwen3-8B**. With 16 users the 128-row chip takes 247.8 mJ a token and `nw45_vlsr2` 249.5, against 241.2.
