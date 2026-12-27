# The machine and the model together: prediction from the equation

Written on 26 December 2026, 7:25 PM Pacific. Nothing of this page was screened or priced before it. Seen: every table of [array_area.md](../results/array_area.md) and [split_by_scale.md](../results/split_by_scale.md), and a comparison of mixers in a smaller model on other chips ([arch_models.md](../results/arch_models.md)).

**The families.** Qwen4-35B-A3B with one part changed. Mixers of equal parameters within 4%, so equal parameters and equal active parameters for a given feed-forward: *grouped* (all 40 layers attend to every key, 20 heads on 2 key heads), *latent* (all 40, 576 numbers a token), *hybrid* (30 recurrent layers, 10 that attend to the 2,048 keys an index picks), *recurrent* (all 40).
Feed-forward: *experts* as they are; *dense, thin* with the experts' active parameters; *dense, full* with their total.

## Bytes, by hand

A step of $U$ users reads or writes, over the bus of 0.90 TB/s (weights of the feed-forward apart):

| | Bytes a user a layer | 16 users, 4k | 32k | 128k |
|---|---|---:|---:|---:|
| grouped | 2,048 S | 5.4 GB, 6 ms | 43 GB, 48 ms | 172 GB, 190 ms |
| latent | 1,152 S | 3.0 GB, 3.4 ms | 24 GB, 27 ms | 97 GB, 107 ms |
| hybrid | 4 MiB of state in 30 layers; 2,048 keys and an index in 10 | 2.7 GB, 3 ms | 3.4 GB, 4 ms | 5.5 GB, 6 ms |
| recurrent | 4 MiB of state, read and written | 2.7 GB, 3 ms | the same | the same |

The experts add 14 GB, 16 ms at 16 users. A tile lasts $t = \max(M, R/r, 8CMA/P)$ clocks and the bus gives it $RCA/B$.

## (a) If dense attention goes

| Corner | Best split I expect at the slices' area | What binds |
|---|---|---|
| grouped, 4k | eight 128x64 or near it, lanes x2, **the bus at three times the clock** | bus over 60% |
| grouped, 32k and 128k | any: the bus is over 90% and all splits with the fast bus are within 3% | bus |
| latent | more multipliers than for grouped, lanes at x1 to x2: 4 times the products for each byte | bus and multipliers |
| hybrid | today's best: eight 128x64, 16 rows, lanes x3, with the fast bus | bus |
| recurrent | **lanes x4 to x5**, six to eight 128x64: the state update runs on lanes | lanes, bus for experts |
| dense thin instead of experts | the bus leaves at 16 users and more; multipliers and ports bind | multipliers |
| a prompt | multipliers and ports for attention, lanes for recurrence | |

**The matrix.** On the hybrid's own point the attention machine loses 10 to 20% (it lacks lanes). The recurrent machine run on grouped attention loses under 5% from 32k on, since only the bus matters there, and 5 to 15% at 4k. So a machine built for recurrence is the safer one. No pair loses over 30% in decode; on prompts up to 40%.

## (b) If bandwidth costs a tenth

At a fixed die and power, tokens/s at 16 users and 32k. At today's price recurrent and hybrid beat grouped by 2 to 3 times. Ten times cheaper bandwidth buys at most 3 to 5 times as much before multipliers bind, since area is left for little else. So **grouped gains most, and still does not overtake the recurrent at 32k.** At 4k all four are within 1.3 of each other already at three times cheaper. Latent never wins at a tenth: it trades bytes for products, and bytes are what became cheap. The best family should change, if at all, from hybrid or recurrent to grouped at 4k and between x3 and x10.

## (c) 64 chips, experts spread

An expert serves 64 times the tokens, $M = 32$: the loader and the bus drop out of the experts ([split_by_scale.md](../results/split_by_scale.md)). What is left on the bus is the caches and the state. So the mixer decides more than on one chip: grouped against recurrent grows from 2 to 3 times at 32k to over 5. The best machine keeps the fast bus only for attention. For the recurrent it wants lanes and multipliers, and loader and fast bus are worth nothing.

**What would surprise me:** a machine for attention that is also the best for recurrence; latent as the best family anywhere at a tenth of the price; a matrix with losses over 30% in decode.
