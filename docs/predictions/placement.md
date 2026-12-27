# What the on-die SRAM should hold first: prediction (Dec 26, 2026, Pacific)

Written before any plan but today's was priced. By hand from today's simulated steps.

**Today's rule** (`plan_residency` in `vlsr/evaluate.py`, `DEFAULT_PRIORITY`): recurrent state, then keys and values, then working buffers, each into the nearest memory with room. Partial sums are not in the list at all: the mapper takes what is left.

**What a byte of the shared SRAM is worth in a step**, base chip (bus from HBM 0.90 TB/s, 256 ports of the local SRAM against 512 of the shared one), Qwen3.5-2B, 64 users:

| A byte that holds | Saves | Time a step |
|---|---|---:|
| recurrent state | 1 byte read and 1 written on the bus | 2.2 ps, and only if that operation waits for the bus. The recurrent update waits for lanes: 0 |
| keys and values | 1 byte read | 1.1 ps |
| a working buffer | about 25 bytes: the buffers of all layers take turns in one place | 28 ps |
| a partial sum | the sums' trip through the local SRAM's half as many ports: about 12 ms for at most 1 MiB | **12,000 ps** |

So the order is the reverse of today's: sums, working buffers, then state and caches in what remains. State and caches lose next to nothing: 1 MiB of them moved out costs 1 to 2 us of a step of milliseconds.

**Predicted with that order** (AccelForge):

| | Today | Mended |
|---|---:|---:|
| Qwen3.5-2B on the base, 64 users, tokens/s | 1,032 | **1,285** (1,250 to 1,310), above the 1,266 of 16 users |
| Qwen4-35B-A3B, one prompt of 4,096, 16 rows loaded a clock, 15 MiB of shared SRAM, over the base | 0.72 | **1.00**, as with 14 and 16 MiB |
| Llama 3.1 8B on the phone, 4 MiB more | 0.989 | 1.000 to 1.002 |

The first: products whose sums move back take 4 times their 16-user time, `lm_head` 12.0 to 6.7 ms, `mlp.down` 7.1 to 4.0, the four products around the state 8.9 to 5.0; 12 ms of 62 go.
The analytic mapper always puts sums in the local SRAM, so only buffers can move there: under 1%.
Headlines: where the shared SRAM is full today (the split, 2 MiB) both SRAMs have equally many ports, so I expect under 1%. On the base at 16 users there was room.
