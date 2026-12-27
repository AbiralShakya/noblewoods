# Five users on clean installs: predictions

Written 26 December 2026, 18:45 Pacific, before any of the five started. Jobs as in [the result](../results/five_users.md).

| Job | Will it finish without help? | Where it will stop |
|---|---|---|
| 1. A circuit designer's own BF16 multiply-add, `vlsr circuit --rtl` | yes, in 10 to 15 minutes after the image is there | nowhere; the long layout says too little |
| 2. An architect's chip file: SRAM ports and loader changed, against ours | with trouble | finding the two fields: no guide names them together |
| 3. An operation 20% faster, to 64 chips | yes, under 3 minutes | 64 by tensor may not divide the heads |
| 4. A config.json we do not bundle, three chips | yes | one 45 nm chip will not hold it or take minutes with no progress |
| 5. Forward and backward at rack scale | with trouble: worst of the five | forward and backward are asked for in two ways by two commands |

Numbers (simulation, to be made by these commands):

- Job 1. The design has three registers, a full 72-bit normalize and round in one stage, and full IEEE subnormals. Predicted against our cell: period 1.6 to 2.2 times, area 1.2 to 1.6, energy an operation 1.1 to 1.5. In the chip: a forward pass at 0.4 to 0.6 of the speed. Direction: worse.
- Job 2. All 512 local macros in use and 16 rows loaded a clock, nothing else changed, Qwen4-35B-A3B, 16 users: 1.25 to 1.35 times the tokens/s of `nw45_vlsr_realistic`.
- Job 3. Attention 20% faster on a forward pass of Qwen3-8B by tensor on 64 B200s: under 1.01 times.
- Job 5. The backward pass takes 1.9 to 2.2 times the forward pass on one chip.
