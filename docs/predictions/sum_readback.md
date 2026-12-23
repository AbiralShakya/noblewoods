# Waiting for a sum: what the array chips lose, and what separate sums give back

Written on 22 December 2026 at 9:50 PM Pacific, before the code. The rule and the RTL behind it are in [attention_rtl.md](../results/attention_rtl.md); the clocks a wave there are known here and are not predictions.

A BF16 sum can be read back 3R + 2 clocks after it is started: 194 on 64 rows, 386 on 128. INT8 takes R + 2. The engine starts folds of the same sum 8 clocks apart.

| `nw45_vlsr_realistic`, decode, 4,096 tokens, tokens/s | Without the wait | One sum | Two | Four |
|---|---:|---:|---:|---:|
| 64x64, Qwen3-8B, 16 users | 263.0 | 200 | 263 | 263 |
| 128x64, Qwen3-8B, 16 users | 328.5 | 142 | 232 | 328 |
| 64x64, Qwen3-8B, 1 user | 66.8 | 45 | 60 | 66 |
| 128x64, Qwen3-8B, 1 user | 55.5 | 30 | 42 | 55 |
| 64x64, Qwen4-35B-A3B, 16 users | 313.5 | 290 | 310 | 313 |
| 128x64, Qwen4-35B-A3B, 16 users | 361.0 | 300 | 340 | 360 |

- One user loses most on 128 rows: no other head's scores fill the gaps, and a weight product has 32 blocks of 8 clocks where 49 are needed.
- Weight products at 16 users lose nothing: 16 clocks a tile and at least 16 blocks an array are more than 194, and 32 blocks more than 386.
- The extra sums never push a plan out of local SRAM. Energy follows the step's length; the additions are under 0.5% of it.
- The rule meets every row of the RTL table within 5%.
